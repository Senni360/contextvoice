"""Bounded, opt-in matched cloud/local ASR; outputs sprint-2 hypotheses on D:."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from contextvoice import llm
from contextvoice.asr.cloud import DEFAULT_GEMINI_MODEL, GeminiAudioEngine, OpenAITranscribeEngine
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.config import DATA_ROOT, secret
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.types import ContextBundle, as_mono16k


def summary(rows: list[dict]) -> dict:
    groups = {}
    for row in rows:
        group = groups.setdefault(
            row["backend"],
            {
                "rows": 0,
                "ok": 0,
                "failures": 0,
                "target_hits": 0,
                "target_count": 0,
                "word_errors": 0,
                "reference_words": 0,
                "term_fa_successful": 0,
                "measured_latency_ms": [],
            },
        )
        group["rows"] += 1
        group["ok" if row["status"] == "ok" else "failures"] += 1
        for key in ("target_hits", "target_count", "word_errors", "reference_words"):
            group[key] += row["metrics"][key]
        if row["status"] == "ok":
            group["term_fa_successful"] += row["metrics"]["term_fa"]
            group["measured_latency_ms"].append(row["timings_ms"]["asr"])
    for group in groups.values():
        group["term_acc"] = (
            group["target_hits"] / group["target_count"] if group["target_count"] else None
        )
        group["wer"] = group["word_errors"] / max(1, group["reference_words"])
        group["term_fa"] = group["term_fa_successful"] if not group["failures"] else None
        latencies = group.pop("measured_latency_ms")
        group["latency_n"] = len(latencies)
        group["p50_ms"] = float(np.percentile(latencies, 50)) if latencies else None
        group["p95_ms"] = float(np.percentile(latencies, 95)) if latencies else None
    return groups


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--dataset", help="Eval interchange dataset label; default manifest parent name"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--allow-cloud", action="store_true", help="Send public speech and context to provider"
    )
    parser.add_argument("--cloud", choices=("gemini", "openai"), default="gemini")
    parser.add_argument("--model")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--budget-usd", type=float, default=4.0)
    parser.add_argument("--local-device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--compare-local-hints", action="store_true")
    parser.add_argument("--cloud-only", action="store_true")
    parser.add_argument("--split")
    args = parser.parse_args(argv)
    if not args.allow_cloud:
        parser.error("explicit --allow-cloud is required before any audio/context transmission")
    if not 1 <= args.limit <= 50 or args.offset < 0:
        parser.error("limit must be 1..50 and offset nonnegative (initial batch: 20 recommended)")
    out = args.out.resolve()
    if not out.is_relative_to(DATA_ROOT.resolve()):
        parser.error("output must live under CONTEXTVOICE_DATA (D:/contextvoice-data)")
    if out.exists():
        parser.error(
            "output directory already exists; choose a new run to avoid duplicate paid calls"
        )
    if args.cloud == "openai" and not secret("OPENAI_API_KEY"):
        print("SKIPPED: OPENAI_API_KEY missing; no OpenAI request sent.")
        return 0
    cloud_model = args.model or (
        DEFAULT_GEMINI_MODEL if args.cloud == "gemini" else "gpt-transcribe"
    )
    if args.cloud == "gemini":
        cloud = GeminiAudioEngine(cloud_model, allow_cloud=True, budget_usd=args.budget_usd)
    else:
        cloud = OpenAITranscribeEngine(cloud_model, allow_cloud=True)
    dataset = load_manifest(args.manifest, split=args.split)
    utterances = dataset.utterances[args.offset : args.offset + args.limit]
    if not utterances:
        parser.error("selection is empty")
    # Validate all selected input/context files before making the first paid call.
    prepared = []
    for utterance in utterances:
        ctx = load_context(utterance.context_path) if utterance.context_path else ContextBundle()
        started = time.perf_counter()
        audio, rate = sf.read(utterance.audio_path, dtype="float32")
        audio = as_mono16k(audio, rate)
        prepared.append(
            (
                utterance,
                audio,
                ctx,
                (time.perf_counter() - started) * 1000,
                hashlib.sha256(utterance.audio_path.read_bytes()).hexdigest(),
            )
        )
    out.mkdir(parents=True)
    metadata = {
        "manifest": str(dataset.manifest_path),
        "manifest_sha256": dataset.sha256,
        "selected": len(prepared),
        "ids": [item[0].id for item in prepared],
        "offset": args.offset,
        "cloud_model": cloud_model,
        "cloud_context": "bounded manifest summary + weighted keywords; no snippets",
        "local_context": "plain plus hints" if args.compare_local_hints else "plain",
        "budget_usd": args.budget_usd,
        "shared_spend_before_usd": llm.spent_usd(),
        "llm_source": str(Path(llm.__file__).resolve()),
        "llm_source_sha256": hashlib.sha256(Path(llm.__file__).read_bytes()).hexdigest(),
        "cloud_source_sha256": hashlib.sha256(
            Path(__file__).parents[1].joinpath("src/contextvoice/asr/cloud.py").read_bytes()
        ).hexdigest(),
    }
    records = []
    cloud_stop_error = None
    consecutive_cloud_failures = 0

    def run(engine, backend, context_enabled, unavailable_type=None):
        nonlocal cloud_stop_error, consecutive_cloud_failures
        for utterance, audio, ctx, load_ms, audio_sha in prepared:
            result, error = None, None
            started = time.perf_counter()
            try:
                if unavailable_type:
                    raise RuntimeError("Local model session unavailable")
                if cloud_stop_error and engine is cloud:
                    error = dict(cloud_stop_error)
                else:
                    result = engine.transcribe(audio, ctx if context_enabled else None)
                    if engine is cloud:
                        consecutive_cloud_failures = 0
            except llm.BudgetExceeded:
                error = {"type": "BudgetExceeded", "message": "Shared guard refused call; no retry"}
                cloud_stop_error = error
            except Exception as exc:  # noqa: BLE001 -- retain failed rows without provider data.
                # Provider exception bodies can contain request/response data. Store type only.
                error = {
                    "type": unavailable_type or type(exc).__name__,
                    "message": "ASR failed; no retry",
                }
                if engine is cloud:
                    consecutive_cloud_failures += 1
                    if consecutive_cloud_failures >= 3:
                        cloud_stop_error = {
                            "type": "CloudBatchStopped",
                            "message": "Skipped after three consecutive cloud failures",
                        }
                        metadata["cloud_batch_stop"] = cloud_stop_error
            elapsed = (time.perf_counter() - started) * 1000
            hypothesis = {
                "schema": "contextvoice.sprint2.hypothesis.v1",
                "dataset": args.dataset or args.manifest.parent.name,
                "id": utterance.id,
                "backend": backend,
                "status": "ok" if result is not None else "error",
                "heard_text": result.text if result is not None else None,
                "transcript": asdict(result) if result is not None else None,
                "audio_sha256": audio_sha,
                "audio_duration_s": len(audio) / 16000,
                "timings_ms": {"audio_load": load_ms, "asr": elapsed},
                "latency_scope": (
                    "fresh cloud ASR incl WAV encoding, shared spend-lock wait and network"
                    if engine is cloud
                    else "fresh warm local ASR; excludes model load/GPU wait"
                ),
                "error": error,
            }
            with (out / "hypotheses.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(hypothesis, ensure_ascii=False) + "\n")
            metrics = score_text(
                utterance.text,
                result.text if result else "",
                utterance.target_terms,
                [term.text for term in ctx.terms],
            ).to_dict()
            scored = {
                **hypothesis,
                "metrics": metrics,
                "cost_usd": cloud.last_cost_usd if engine is cloud and result else None,
            }
            records.append(scored)
            with (out / "scores.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(scored, ensure_ascii=False) + "\n")
            (out / "summary.json").write_text(
                json.dumps({**metadata, "results": summary(records)}, indent=2), encoding="utf-8"
            )
            print(f"{backend}: {utterance.id} {hypothesis['status']} {elapsed:.0f}ms", flush=True)

    # Cloud round completes before acquiring the shared GPU; never hold GPU during network calls.
    run(cloud, cloud_model, True)
    if not args.cloud_only:
        local = WhisperEngine(device=args.local_device, local_files_only=True, lock_timeout=30)
        started = time.perf_counter()
        session_entered = False
        try:
            with local.session():
                session_entered = True
                metadata["local_session_setup_ms"] = (time.perf_counter() - started) * 1000
                run(local, "whisper", False)
                if args.compare_local_hints:
                    run(local, "whisper-context", True)
        except Exception as exc:
            if session_entered:
                raise
            metadata["local_session_error_type"] = type(exc).__name__
            run(local, "whisper", False, type(exc).__name__)
            if args.compare_local_hints:
                run(local, "whisper-context", True, type(exc).__name__)
        finally:
            local.close()
    metadata["shared_spend_after_usd"] = llm.spent_usd()
    metadata["cloud_reported_cost_usd"] = sum(row["cost_usd"] or 0 for row in records)
    (out / "summary.json").write_text(
        json.dumps({**metadata, "results": summary(records)}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary(records), indent=2))
    return int(any(row["status"] != "ok" for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
