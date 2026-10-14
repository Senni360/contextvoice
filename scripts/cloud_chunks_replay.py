"""Serial, wall-clock-paced COPIED audio replay; aggregate-only stdout.

Saves private transcript outputs only on D:, compatible with the sprint gold
rescoring command. No reference labels or app text influence engine requests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from contextvoice.app.streaming import StreamingConfig, StreamingSession
from contextvoice.asr.cloud_chunks import CloudChunkEngine
from contextvoice.types import SAMPLE_RATE, as_mono16k


def private_path(value):
    path = Path(value).resolve()
    if path.drive.casefold() != "d:":
        raise ValueError("copied audio and private outputs must resolve to D:")
    return path


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def language_group(row):
    code = row.get("language")
    return "en" if code == "en" else "nl_mixed" if code in {"nl", "mixed"} else "unknown"


def select(rows, split, count, min_s, max_s, priority_ids, groups=("en", "nl_mixed", "unknown")):
    chosen = []
    for group in groups:
        eligible = [r for r in rows if r["split"] == split and language_group(r) == group
                    and min_s <= r["duration_s"] <= max_s]
        # Prefer the shared fixed eval cohort for eventual gold/output comparison;
        # include an unchecked control candidate where possible. Never inspect text.
        eligible.sort(key=lambda r: (r["id"] not in priority_ids,
                                     not bool(r.get("control_candidate")), str(r["id"])))
        chosen.extend(eligible[:count])
    if not chosen:
        raise ValueError("insufficient recordings in requested frozen cohort")
    return chosen


class ObservedEngine(CloudChunkEngine):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.call_metadata = []

    def transcribe(self, audio, ctx=None):
        started = time.perf_counter()
        try:
            transcript = super().transcribe(audio, ctx)
        except Exception as error:
            self.call_metadata.append({"status": "failed", "error_kind": type(error).__name__,
                                       "client_wall_ms": (time.perf_counter()-started)*1000,
                                       "audio_seconds": len(audio)/SAMPLE_RATE})
            raise
        self.call_metadata.append({"status": "ok", **self.last_metadata})
        return transcript


def replay(samples, engine, config, capture_s, stop_timeout_s):
    stream = StreamingSession(engine, config=config)
    started = time.perf_counter()
    block = max(1, round(capture_s * SAMPLE_RATE))
    lag_ms = 0.0
    pushed = 0
    try:
        for offset in range(0, len(samples), block):
            end = min(offset + block, len(samples))
            due = started + end / SAMPLE_RATE
            remaining = due - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            lag_ms = max(lag_ms, (time.perf_counter() - due)*1000)
            if stream.snapshot().state != "recording":
                break
            stream.push(samples[offset:end])
            pushed = end
        before = stream.snapshot()
        stopped = time.perf_counter()
        result = stream.stop(stop_timeout_s)
        stop_wall_ms = (time.perf_counter() - stopped)*1000
        closed = stream.wait_closed(stop_timeout_s)
        return result, before, stop_wall_ms, lag_ms, closed, pushed == len(samples)
    finally:
        stream.cancel()
        stream.wait_closed(stop_timeout_s)


def summarize(records):
    successful = [r for r in records if r["status"] == "ok"]
    def percentile(field, q):
        values = [r[field] for r in successful if isinstance(r.get(field), (int, float))]
        return round(float(np.percentile(values, q)), 3) if values else None
    calls = [c for r in records for c in r.get("calls", [])]
    return {
        "attempted": len(records), "completed": len(successful),
        "statuses": dict(Counter(r["status"] for r in records)),
        "stop_to_backend_text_ms_p50": percentile("stop_wall_ms", 50),
        "stop_to_backend_text_ms_p95": percentile("stop_wall_ms", 95),
        "final_audio_s_p50": percentile("final_audio_s", 50),
        "committed_before_stop_fraction_p50": percentile("committed_fraction", 50),
        "capture_max_lag_ms": round(max((r.get("capture_max_lag_ms", 0) for r in records), default=0), 3),
        "asr_calls": len(calls), "failed_asr_calls": sum(c["status"] != "ok" for c in calls),
        "timestamped_calls": sum(c.get("timestamps") == "validated" for c in calls),
        "provider_languages": dict(Counter(c["language"] for c in calls if c.get("language"))),
        "recorded_cost_usd": sum(c.get("cost_usd") or 0 for c in calls),
        "all_workers_closed": all(r.get("worker_closed", False) for r in records),
        "all_audio_paced": all(r.get("all_audio_paced", False) for r in records),
        "provisional_control_candidates": sum(bool(r.get("control_candidate")) for r in records),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=r"D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--per-language", type=int, default=2)
    parser.add_argument("--language-groups", nargs="+", choices=["en", "nl_mixed", "unknown"],
                        default=["en", "nl_mixed", "unknown"])
    parser.add_argument("--min-seconds", type=float, default=6)
    parser.add_argument("--max-seconds", type=float, default=30)
    parser.add_argument("--priority-items", default=r"D:\contextvoice-data\runs\s3-u-eval\items.jsonl")
    parser.add_argument("--model", default="elevenlabs/scribe-v2")
    parser.add_argument("--chunk-seconds", type=float, default=3)
    parser.add_argument("--capture-seconds", type=float, default=.1)
    parser.add_argument("--stop-timeout", type=float, default=45)
    parser.add_argument("--allow-cloud", action="store_true")
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error("--allow-cloud is required; copied audio leaves this device via OpenRouter")
    if not 1 <= args.per_language <= 8:
        parser.error("per-language must be in [1,8]")
    for value in (args.min_seconds, args.max_seconds, args.chunk_seconds,
                  args.capture_seconds, args.stop_timeout):
        if not math.isfinite(value) or value <= 0:
            parser.error("time values must be finite and positive")
    manifest, out = private_path(args.manifest), private_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"frozen.json").exists() or (out/"records.jsonl").exists():
        parser.error("output already contains a frozen run; use a new output directory")
    priority_path = private_path(args.priority_items)
    priority_ids = {r["id"] for r in read_rows(priority_path)} if priority_path.exists() else set()
    rows = select(read_rows(manifest), args.split, args.per_language,
                  args.min_seconds, args.max_seconds, priority_ids, args.language_groups)
    freeze = {
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "model": args.model, "split": args.split, "language": None,
        "chunk_s": args.chunk_seconds, "holdback_s": 1, "overlap_s": .6,
        "capture_s": args.capture_seconds, "correction": "none", "hints": False,
        "mode": "overlapping_batch_cloud_chunks", "parallel_clips": 1,
        "selection": "fixed ids; shared-eval membership then unchecked control flag then id",
        "language_groups": args.language_groups, "min_seconds": args.min_seconds,
        "max_seconds": args.max_seconds,
        "items": [{"id": r["id"], "language_group": language_group(r),
                   "duration_s": r["duration_s"], "control_candidate": r.get("control_candidate", False)} for r in rows],
    }
    write_json(out/"frozen.json", freeze)
    records = []
    with httpx.Client() as client:
        engine = ObservedEngine(model=args.model, allow_cloud=True, language=None,
                                http_client=client, missing_timestamps="error")
        config = StreamingConfig(chunk_s=args.chunk_seconds, max_audio_s=max(120, args.max_seconds))
        for item in rows:
            engine.call_metadata = []
            row = {"id": item["id"], "arm": "cloud-chunks/" + args.model,
                   "engine_family": args.model.split("/")[0],
                   "reference_exclude_families": [args.model.split("/")[0]],
                   "split": args.split, "language": item.get("language"),
                   "language_group": language_group(item), "language_human_verified": False,
                   "control_candidate": item.get("control_candidate", False),
                   "status": "failed", "text": "", "output_kind": "transcript",
                   "latency_kind": "actual_paced_last_audio_sample_to_backend_text",
                   "label_tier": "unscored", "gold": False}
            try:
                audio_path = private_path(manifest.parent/item["audio"])
                samples, rate = sf.read(audio_path, dtype="float32")
                samples = as_mono16k(samples, rate)
                result, before, stop_ms, lag_ms, closed, all_paced = replay(
                    samples, engine, config, args.capture_seconds, args.stop_timeout)
                row.update(status="ok" if result.status == "complete" and closed and all_paced else "failed",
                           backend_status=result.status, text=result.text, raw_text=result.raw_text,
                           stop_wall_ms=stop_ms, client_latency_ms=stop_ms,
                           stop_engine_ms=result.stop_latency_ms, metrics=result.metrics,
                           issues=list(result.issues), audio_seconds=len(samples)/SAMPLE_RATE,
                           capture_max_lag_ms=lag_ms, worker_closed=closed, all_audio_paced=all_paced,
                           committed_before_stop_s=before.committed_s,
                           committed_fraction=before.committed_s/(len(samples)/SAMPLE_RATE),
                           final_audio_s=result.metrics["final_audio_s"])
                if not closed:
                    raise RuntimeError("worker did not drain")
            except Exception as error:  # noqa: BLE001 -- never echo private/provider exception text.
                row["error_kind"] = type(error).__name__  # Never echo provider/input exception text.
            row["calls"] = engine.call_metadata
            records.append(row)
            with (out/"records.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")
            aggregate = {
                "overall": summarize(records),
                "by_language": {g: summarize([r for r in records if r["language_group"] == g])
                                for g in ("en", "nl_mixed", "unknown")},
                "composer_editable": "not measured", "physical_microphone": "not measured",
                "accuracy_and_genuine_wrong_changes": "not measured; user gold pending",
                "label_note": "language/control flags are unchecked app-text heuristics; no sent labels",
                "mode": "overlapping_batch_cloud_chunks", "parallel_clips": 1,
            }
            write_json(out/"summary.json", aggregate)
            print(json.dumps({"completed_clips": len(records), "status": row["status"],
                              "language_group": row["language_group"], "aggregate": aggregate["overall"]}), flush=True)
            if not row.get("worker_closed", False):
                break  # Never queue another recording behind an undrained engine.
    return 0 if len(records) == len(rows) and all(r["status"] == "ok" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
