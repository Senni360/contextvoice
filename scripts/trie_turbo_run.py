"""Resumable GPU-only Torch turbo trie research; authorization file is mandatory."""

from __future__ import annotations

import argparse
import faulthandler
import gc
import importlib.metadata
import inspect
import json
import statistics
import time
import traceback
from datetime import UTC, datetime

from trie_turbo_download import CHECKPOINT, caches, sha256
from trie_turbo_protocol import PROTOCOL, RUN, STRENGTHS, choose_strength, read_json

AUTH = RUN / "gpu-authorized.json"
FROZEN = RUN / "winner.json"
FINISH = datetime(2026, 10, 12, 18, 35, tzinfo=UTC)


def phase(message):
    print(json.dumps({"phase": message, "at": datetime.now(UTC).isoformat()}), flush=True)


def load_turbo_cpu():
    """Same official weights, mmap + FP16 construction avoids a duplicate FP32 model."""
    import torch
    from whisper.model import ModelDimensions, Whisper

    phase("checkpoint CPU mmap begin")
    checkpoint = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=True, mmap=True)
    phase("checkpoint CPU mmap complete")
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float16)
        phase("FP16 CPU model construction begin")
        model = Whisper(ModelDimensions(**checkpoint["dims"]))
    finally:
        torch.set_default_dtype(previous)
    phase("CPU load_state_dict begin")
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    phase("CPU load_state_dict complete")
    return model


class DeadlineFilter:
    """Stop between decoder steps so a long row cannot consume the cleanup reserve."""

    def __init__(self, deadline):
        self.deadline = deadline

    def apply(self, logits, tokens):
        if time.monotonic() >= self.deadline - 10:
            raise TimeoutError("GPU deadline reached inside decode; release for cleanup")


def atomic_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def authorized(path=AUTH):
    if not path.exists():
        raise PermissionError(f"lead authorization required: {path}")
    grant = read_json(path)
    if grant.get("authorized") is not True:
        raise PermissionError("authorization must explicitly set authorized=true")
    until = grant.get("expires_at") or grant.get("deadline")
    if until and datetime.fromisoformat(until) <= datetime.now(UTC):
        raise PermissionError("lead GPU authorization expired")
    return grant


def validate(protocol):
    if sha256(CHECKPOINT) != protocol["checkpoint_sha256"]:
        raise ValueError("checkpoint differs from frozen official SHA")
    from pathlib import Path

    from whisper import decoding

    if sha256(inspect.getfile(decoding)) != protocol["decoding_source_sha256"]:
        raise ValueError("installed private decoding API changed since protocol freeze")
    for dependency, version in protocol["dependencies"].items():
        if importlib.metadata.version(dependency) != version:
            raise ValueError(f"dependency changed since protocol freeze: {dependency}")

    for row in protocol["dev"] + protocol["controls"] + protocol["test"]:
        if sha256(row["audio_path"]) != row["audio_sha256"]:
            raise ValueError(f"audio changed: {row['id']}")
        if sha256(row["context_path"]) != row["context_sha256"]:
            raise ValueError(f"ordinary context changed: {row['id']}")
    if (
        sha256(Path(__file__).parents[1] / "src/contextvoice/decoder/bias.py")
        != protocol["trie_source_sha256"]
    ):
        raise ValueError("shared trie implementation changed")


def decode_row(model, row, strengths, deadline):
    import soundfile as sf
    import torch
    import whisper
    from whisper.decoding import DecodingOptions, DecodingTask

    from contextvoice.decoder.whisper_adapter import configure_task
    from contextvoice.types import ContextBundle, Term, as_mono16k

    started = time.perf_counter()
    audio, rate = sf.read(row["audio_path"], dtype="float32")
    audio = as_mono16k(audio, rate)
    if not 0 < len(audio) <= 30 * 16000:
        raise ValueError("single-chunk experiment requires (0,30] s audio; never truncate")
    raw = row["context"]
    ctx = ContextBundle(
        terms=[Term(**term) for term in raw["terms"]],
        summary=raw.get("summary", ""),
        snippets=raw.get("snippets", []),
    )
    # Encode once per row, identically shared between strengths. Report its full cost for each arm.
    mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(audio), n_mels=model.dims.n_mels)
    features = model.encoder(mel.unsqueeze(0).to("cuda").half())
    torch.cuda.synchronize()
    frontend_ms = (time.perf_counter() - started) * 1000
    result = {
        **row,
        "duration_seconds": len(audio) / 16000,
        "arms": {},
        "frontend_ms": frontend_ms,
        "arm_order": strengths,
    }
    for strength in strengths:
        if time.monotonic() >= deadline - 20:
            raise TimeoutError("slot cleanup reserve reached between strength calls")
        authorized()
        started = time.perf_counter()
        task = DecodingTask(
            model,
            DecodingOptions(
                language="en",
                task="transcribe",
                beam_size=5,
                without_timestamps=True,
                fp16=True,
                temperature=0,
                prompt=None,
                prefix=None,
            ),
        )
        ranker = configure_task(task, ctx, strength=strength, max_terms=64)
        task.logit_filters.append(DeadlineFilter(deadline))
        try:
            decoded = task.run(features)[0]
            torch.cuda.synchronize()
            decode_ms = (time.perf_counter() - started) * 1000
            result["arms"][str(strength)] = {
                "text": decoded.text.strip(),
                "decode_ms": decode_ms,
                "latency_ms": frontend_ms + decode_ms,
                "nbest": ranker.hypotheses,
                "status": "ok",
            }
        finally:
            task.inference.cleanup_caching()
            del task, ranker
    del features, mel
    return result


def metrics(rows, strength):
    from contextvoice.eval.metrics import score_text

    scores = [
        score_text(
            row["text"],
            row["arms"][str(strength)]["text"],
            row["target_terms"],
            [t["text"] for t in row["context"]["terms"]],
        )
        for row in rows
    ]
    targets = sum(s.target_count for s in scores)
    words = sum(s.reference_words for s in scores)
    timings = [row["arms"][str(strength)]["latency_ms"] for row in rows]
    return {
        "utterances": len(rows),
        "term_hits": sum(s.target_hits for s in scores),
        "term_targets": targets,
        "term_accuracy": sum(s.target_hits for s in scores) / targets if targets else None,
        "false_terms": sum(s.term_fa for s in scores),
        "false_terms_per_utterance": sum(s.term_fa for s in scores) / len(rows),
        "word_errors": sum(s.word_errors for s in scores),
        "reference_words": words,
        "wer": sum(s.word_errors for s in scores) / words,
        "warm_frontend_plus_decode_p50_ms": statistics.median(timings),
        "warm_frontend_plus_decode_p95_ms": sorted(timings)[int(0.95 * (len(timings) - 1))],
        "rtf": sum(timings) / (1000 * sum(row["duration_seconds"] for row in rows)),
    }


def summarize(stage, protocol, records):
    rows = [record["result"] for record in records if record.get("status") == "ok"]
    expected = protocol["dev"] + protocol["controls"] if stage == "dev" else protocol["test"]
    strengths = STRENGTHS if stage == "dev" else sorted({0.0, read_json(FROZEN)["strength"]})
    complete = {r["id"] for r in rows} == {r["id"] for r in expected}
    report = {
        "stage": stage,
        "complete": complete,
        "planned": len(expected),
        "succeeded": len(rows),
        "failed_attempts": sum(r["status"] == "error" for r in records),
        "protocol_sha256": sha256(PROTOCOL),
        "paid_spend_usd": 0,
        "timing": "frontend (audio load/mel/encoder) shared per row; each arm includes "
        "full frontend cost plus its decode; cold model loads recorded per batch",
        "summary": {str(s): metrics(rows, s) for s in strengths} if rows else {},
        "by_cohort": {
            cohort: {
                str(s): metrics([r for r in rows if r["cohort"] == cohort], s) for s in strengths
            }
            for cohort in sorted({r["cohort"] for r in rows})
        },
    }
    if stage == "dev" and complete:
        winner, totals = choose_strength(rows)
        frozen = {
            "strength": winner,
            "created_at": datetime.now(UTC).isoformat(),
            "protocol_sha256": sha256(PROTOCOL),
            "dev_record_sha256": sha256(RUN / "dev.jsonl"),
            "selection_totals": totals,
            "dev_ids": [r["id"] for r in rows],
            "no_test_calls_before_freeze": not (RUN / "test.jsonl").exists(),
        }
        if FROZEN.exists() and read_json(FROZEN)["strength"] != winner:
            raise ValueError("existing frozen winner differs; never overwrite")
        if not FROZEN.exists():
            atomic_json(FROZEN, frozen)
        report["winner"] = read_json(FROZEN)
    atomic_json(RUN / f"{stage}-summary.json", report)
    return report


def run(stage, max_seconds=480):
    faulthandler.enable(all_threads=True)
    phase("runner entered")
    caches()
    protocol = read_json(PROTOCOL)
    if stage == "test":
        frozen = read_json(FROZEN)
        if frozen["protocol_sha256"] != sha256(PROTOCOL):
            raise ValueError("TEST protocol differs from frozen DEV selection")
        strengths = sorted({0.0, frozen["strength"]})
        selected = protocol["test"]
    else:
        strengths = STRENGTHS
        selected = protocol["controls"] + protocol["dev"]
    authorized()
    phase("validation begin")
    validate(protocol)
    phase("validation complete")
    import torch

    from contextvoice.util import gpu_lock

    torch.set_num_threads(2)
    torch.manual_seed(protocol["seed"])
    path = RUN / f"{stage}.jsonl"
    records = (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )
    if any(record["protocol_sha256"] != sha256(PROTOCOL) for record in records):
        raise ValueError("existing inference records used a different protocol")
    done = {r["id"] for r in records if r["status"] == "ok"}
    remaining = [row for row in selected if row["id"] not in done]
    grant = authorized()
    seconds = min(max_seconds, 480, (FINISH - datetime.now(UTC)).total_seconds())
    expiry = grant.get("expires_at") or grant.get("deadline")
    if expiry:
        seconds = min(seconds, (datetime.fromisoformat(expiry) - datetime.now(UTC)).total_seconds())
    if seconds < 30:
        raise TimeoutError("experiment deadline or GPU slot too close")
    deadline = time.monotonic() + seconds
    for offset in range(0, len(remaining), 16):
        if time.monotonic() >= deadline - 40:
            break
        batch = remaining[offset : offset + 16]
        model = None
        with gpu_lock(timeout=10):
            try:
                authorized()
                cold_start = time.perf_counter()
                model = load_turbo_cpu()
                phase("GPU transfer begin")
                model = model.half().to("cuda").eval()
                phase("GPU transfer complete")
                torch.cuda.synchronize()
                cold_ms = (time.perf_counter() - cold_start) * 1000
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode():
                    for row in batch:
                        if time.monotonic() >= deadline - 20:
                            break
                        order = strengths if len(done) % 2 == 0 else list(reversed(strengths))
                        try:
                            result = decode_row(model, row, order, deadline)
                            record = {
                                "id": row["id"],
                                "status": "ok",
                                "result": result,
                                "protocol_sha256": sha256(PROTOCOL),
                                "batch_cold_load_ms": cold_ms,
                            }
                            done.add(row["id"])
                        except Exception as exc:  # noqa: BLE001 -- retain concrete errors and stop
                            record = {
                                "id": row["id"],
                                "status": "error",
                                "error": str(exc),
                                "error_type": type(exc).__name__,
                                "traceback": traceback.format_exc(),
                                "protocol_sha256": sha256(PROTOCOL),
                            }
                        records.append(record)
                        with path.open("a", encoding="utf-8") as handle:
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                        print(
                            json.dumps(
                                {
                                    "stage": stage,
                                    "id": row["id"],
                                    "status": record["status"],
                                    "done": len(done),
                                }
                            ),
                            flush=True,
                        )
                        if record["status"] == "error":
                            # Retain failure; stop on incompatibility rather than spending the slot.
                            break
            finally:
                model = None
                gc.collect()
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                torch.cuda.empty_cache()
                with (RUN / "batches.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(
                        json.dumps(
                            {
                                "stage": stage,
                                "rows_done": len(done),
                                "cold_load_ms": locals().get("cold_ms"),
                                "peak_allocated_bytes": peak,
                                "post_cleanup_allocated_bytes": torch.cuda.memory_allocated(),
                                "post_cleanup_reserved_bytes": torch.cuda.memory_reserved(),
                                "ended_at": datetime.now(UTC).isoformat(),
                            }
                        )
                        + "\n"
                    )
        # Release GPU lock and all VRAM at every 16-row boundary.
        if records and records[-1]["status"] == "error":
            break
    report = summarize(stage, protocol, records)
    print(json.dumps({k: v for k, v in report.items() if k != "by_cohort"}, indent=2), flush=True)
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    parser.add_argument("--max-seconds", type=int, default=480)
    args = parser.parse_args()
    try:
        result_code = run(args.stage, args.max_seconds)
    except Exception as exc:
        RUN.mkdir(parents=True, exist_ok=True)
        with (RUN / "launch-failures.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "stage": args.stage,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(),
                        "at": datetime.now(UTC).isoformat(),
                    }
                )
                + "\n"
            )
        raise
    raise SystemExit(result_code)
