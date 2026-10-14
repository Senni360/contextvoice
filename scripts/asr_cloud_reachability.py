"""Discover public OpenRouter audio models and optionally probe guarded transport.

No transcript, audio, secret, provider response, or raw exception is emitted.
Use a short public/synthetic PCM WAV on D: for probes. Paid transport is owned
by openrouter_transcribe, never implemented here. The $1 cap is cumulative for
the s3-u-azure ledger tag, including unresolved reservations.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

from contextvoice.asr.audio_catalog import CatalogError, fetch_catalog, save_catalog


def d_path(value: str) -> Path:
    path = Path(value).resolve()
    if path.drive.upper() != "D:":
        raise argparse.ArgumentTypeError("Artifacts/audio must be on D:")
    return path


def transport_class(worktree: Path | None = None):
    if worktree is not None:
        # Read-only integration with the assigned transport worktree before lead
        # cherry-picks. PYTHONPATH still points at this discovery worker's src.
        import contextvoice.asr
        directory = worktree.resolve() / "src" / "contextvoice" / "asr"
        if not (directory / "openrouter_transcribe.py").is_file():
            raise ImportError("transport unavailable")
        contextvoice.asr.__path__.append(str(directory))
    module = importlib.import_module("contextvoice.asr.openrouter_transcribe")
    return module.OpenRouterTranscribeEngine


def ledger_totals() -> tuple[float, float]:
    """Aggregate this tag's cumulative net spend and outstanding reservations."""
    from contextvoice import llm
    with llm._LEDGER_LOCK:
        net = llm._spent_unlocked("s3-u-azure")
        pending = {}
        if llm.LEDGER.exists():
            for line in llm.LEDGER.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                if row.get("tag") != "s3-u-azure" or not row.get("request_id"):
                    continue
                if row.get("status") == "reserved":
                    pending[row["request_id"]] = float(row["cost_usd"])
                elif row.get("status") in {"settled", "rejected"}:
                    pending.pop(row["request_id"], None)
    return net, sum(pending.values())


def probe_models(catalog: dict, audio, *, engine_class, model_ids=None, prior_results=(), on_result=None) -> list[dict]:
    """One bounded request per selected model; no retries or transcript storage."""
    rows = catalog["models"]
    if model_ids is not None:
        wanted = set(model_ids)
        found = {row["id"] for row in rows}
        if wanted - found:
            raise ValueError("Selected model absent from current audio catalog")
        rows = [row for row in rows if row["id"] in wanted]
    # Deliver dedicated ASR reachability before large conversational variants.
    rows = sorted(rows, key=lambda row: (row["endpoint"] != "audio/transcriptions", ":batch" in row["id"], row["id"]))
    results = list(prior_results)
    attempted = {row["id"] for row in results}
    for row in rows:
        if row["id"] in attempted:
            continue
        start = time.perf_counter()
        result = {"id": row["id"], "endpoint": row["endpoint"], "hints_requested": False}
        try:
            engine = engine_class(
                model=row["id"], endpoint=row["endpoint"], catalog_entry=row,
                allow_cloud=True, hints=False, language=None, max_audio_seconds=60,
                max_tokens=512, tag="s3-u-azure", budget_usd=1.0, timeout_s=60,
            )
            transcript = engine.transcribe(audio)
            result["status"] = "reachable" if transcript.text.strip() else "empty_output"
            import math
            engine_ms = getattr(transcript, "latency_ms", None)
            if type(engine_ms) in (int, float) and math.isfinite(engine_ms) and engine_ms >= 0:
                result["engine_latency_ms"] = engine_ms
            # Response/metadata can contain arbitrary upstream material. Only
            # numeric measurements are copied; even metadata strings are dropped.
            metadata = getattr(transcript, "metadata", {})
            for key in ("cost_usd", "request_latency_ms", "client_latency_ms"):
                value = metadata.get(key)
                if type(value) in (int, float):
                    if math.isfinite(value) and value >= 0:
                        result[key] = value
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            # Avoid exception messages: provider failures may echo inputs/keys.
            result["status"] = "failed"
            safe_types = {"BudgetExceeded", "OpenRouterUnavailable", "CloudASRTimeout",
                          "CloudASRError", "ValueError", "HTTPStatusError"}
            name = type(exc).__name__
            result["failure_kind"] = name if name in safe_types else "transport_failure"
            # Wrapper errors intentionally suppress text but retain typed
            # exception context. Read only numeric HTTP status, never messages.
            cause = exc
            for _ in range(5):
                code = getattr(getattr(cause, "response", None), "status_code", None)
                if type(code) is int:
                    status = code
                    break
                cause = getattr(cause, "__cause__", None) or getattr(cause, "__context__", None)
                if cause is None:
                    break
            if type(status) is int:
                result["http_status"] = status
        result["wall_latency_ms"] = round((time.perf_counter() - start) * 1000, 3)
        results.append(result)
        if on_result is not None:
            on_result(results)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=d_path,
                        default=Path(r"D:\contextvoice-data\runs\s3-u-azure\audio-catalog.json"))
    parser.add_argument("--no-endpoints", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Reuse saved catalog and skip previously attempted probes")
    parser.add_argument("--probe", action="store_true", help="Authorize bounded OpenRouter fixture probes")
    parser.add_argument("--audio", type=d_path, help="Public/synthetic PCM WAV; never installed-app data")
    parser.add_argument("--models", nargs="+", help="Probe subset; default all catalog audio models")
    parser.add_argument("--transport-worktree", type=Path)
    args = parser.parse_args()
    try:
        catalog = (json.loads(args.output.read_text(encoding="utf-8")) if args.resume
                   else fetch_catalog(include_endpoints=not args.no_endpoints))
        save_catalog(catalog, args.output)
        if args.probe:
            if args.audio is None:
                parser.error("--probe requires --audio public/synthetic fixture on D:")
            import soundfile as sf
            import numpy as np
            info = sf.info(args.audio)
            if info.samplerate != 16000 or info.channels != 1 or not 0 < info.frames <= 60 * info.samplerate:
                raise ValueError("Fixture must be mono16k and at most60seconds")
            fixture_hash = hashlib.sha256(args.audio.read_bytes()).hexdigest()
            previous_hash = catalog.get("reachability", {}).get("fixture_sha256") if isinstance(catalog.get("reachability"), dict) else None
            if args.resume and previous_hash is not None and previous_hash != fixture_hash:
                raise ValueError("Resume requires the same fixture")
            audio, rate = sf.read(args.audio, dtype="float32")
            if rate != 16000 or audio.ndim != 1 or not 0 < len(audio) <= 60 * rate or not np.isfinite(audio).all():
                raise ValueError("Fixture must be finite mono16k and at most60seconds")
            def checkpoint(results):
                catalog["probes"] = results
                catalog["reachability"] = {"status": "in_progress", "attempted": len(results),
                                           "reachable": sum(row["status"] == "reachable" for row in results),
                                           "fixture_sha256": fixture_hash}
                save_catalog(catalog, args.output)
            rows = probe_models(catalog, audio, engine_class=transport_class(args.transport_worktree),
                                model_ids=args.models, prior_results=catalog.get("probes", []) if args.resume else (),
                                on_result=checkpoint)
            catalog["probes"] = rows
            ledger_spend, pending_reserves = ledger_totals()
            settled_cost = sum(row.get("cost_usd", 0) for row in rows)
            catalog["reachability"] = {
                "fixture_kind": "caller_supplied_public_or_synthetic", "fixture_seconds": len(audio) / rate,
                "attempted": len(rows), "reachable": sum(row["status"] == "reachable" for row in rows),
                "empty_output": sum(row["status"] == "empty_output" for row in rows),
                "failed": sum(row["status"] == "failed" for row in rows),
                "accuracy": "not_measured", "streaming_audio_input": "not_measured",
                "guard_refused": sum(row.get("failure_kind") == "BudgetExceeded" for row in rows),
                "timing_boundary": "engine construction + validation + encoding + guard + upload/HTTP + returned text; excludes composer",
                "timed_concurrency": 1,
                "failure_counts": dict(Counter(row.get("failure_kind") for row in rows if row["status"] == "failed")),
                "dedicated_reachable": sum(row["status"] == "reachable" and row["endpoint"] == "audio/transcriptions" for row in rows),
                "chat_reachable": sum(row["status"] == "reachable" and row["endpoint"] == "chat/completions" for row in rows),
                "fixture_sha256": fixture_hash, "finished_at": datetime.now(timezone.utc).isoformat(),
                "settled_cost_usd": settled_cost, "ledger_net_spend_usd": ledger_spend,
                "unresolved_reservations_usd": pending_reserves,
                "failure_interpretation": "Guard/validation refusal is not provider unreachability; no retries; single-fixture observations only",
            }
            save_catalog(catalog, args.output)
        summary = {"counts": catalog["counts"], "metadata_errors": len(catalog["metadata_errors"]),
                   "reachability": catalog["reachability"], "output": str(args.output)}
        print(json.dumps(summary))
        return 0
    except Exception:
        print("Catalog/probe run failed; details suppressed to protect payloads.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
