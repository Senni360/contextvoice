"""Paced replay of COPIED real recordings; private outputs only on D:.

No cloud calls. stdout is aggregate-only. Baselines are never references. This is
last captured sample -> returned local ASR text, not physical mic / composer UI.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import soundfile as sf

from contextvoice.app.streaming import StreamingConfig, StreamingModelWorker, StreamingSession
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.types import SAMPLE_RATE, as_mono16k


def on_data_drive(path: str | Path) -> Path:
    resolved = Path(path).resolve()
    if resolved.drive.casefold() != "d:":
        raise ValueError("recordings and output must resolve to D:")
    return resolved


def language_group(row: dict) -> tuple[str, str]:
    """Strata are manifest heuristic/provider evidence, never human language gold."""
    value = row.get("language_group") or row.get("language_hint") or row.get("language")
    if isinstance(value, dict):
        value = value.get("group") or value.get("code")
    source = (
        row.get("language_heuristic")
        or row.get("language_provenance")
        or row.get("language_source")
        or "manifest_unchecked_baseline_heuristic"
    )
    if isinstance(source, dict):
        source = source.get("method") or source.get("source") or "manifest_heuristic"
    if isinstance(value, str):
        code = value.casefold().replace("-", "_")
        if code in {"nl", "dutch", "mixed", "nl_mixed", "dutch_mixed", "dutch/mixed"}:
            return "dutch_mixed", str(source)
        if code in {"en", "english"}:
            return "english", str(source)
    return "uncertain", str(source)


class _LanguageProxy:
    def __init__(self, backend, codes):
        self._backend, self._codes = backend, codes

    def __getattr__(self, name):
        return getattr(self._backend, name)

    def transcribe(self, *args, **kwargs):
        segments, info = self._backend.transcribe(*args, **kwargs)
        code = getattr(info, "language", None)
        if isinstance(code, str) and len(code) <= 8 and code.isalpha():
            self._codes.append(code)
        return segments, info


class ReplayWhisper(WhisperEngine):
    """Observe public backend language info without changing shared ASR files."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.detected_languages = []

    def _load_backend(self):
        return _LanguageProxy(super()._load_backend(), self.detected_languages)


def select_rows(
    manifest: Path, *, split: str, per_language: int, min_s: float, max_s: float
) -> list[dict]:
    groups: dict[str, list] = {"english": [], "dutch_mixed": [], "uncertain": []}
    for line in manifest.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        duration = row.get("duration_s", 0)
        if not row.get("audio") or not min_s <= duration <= max_s:
            continue
        if split != "all" and row.get("split") != split:
            continue
        group, source = language_group(row)
        row = {**row, "replay_language_group": group, "replay_language_source": source}
        groups[group].append(row)
    # Input clip ids, not transcript quality, select the cohort before ASR.
    chosen = []
    for rows in groups.values():
        chosen.extend(sorted(rows, key=lambda r: str(r["id"]))[:per_language])
    return chosen


def replay(samples, engine, config, capture_chunk_s, stop_timeout_s):
    stream = StreamingSession(engine, config=config)
    started = time.perf_counter()
    block = max(1, round(capture_chunk_s * SAMPLE_RATE))
    max_lag_ms = 0.0
    try:
        for offset in range(0, len(samples), block):
            end = min(offset + block, len(samples))
            # Wait for real capture time, not an artificial ASR delay.
            due = started + end / SAMPLE_RATE
            remaining = due - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            max_lag_ms = max(max_lag_ms, (time.perf_counter() - due) * 1000)
            if stream.snapshot().state != "recording":
                break
            stream.push(samples[offset:end])
        before_stop = stream.snapshot()
        t0 = time.perf_counter()
        result = stream.stop(stop_timeout_s)
        stop_wall_ms = (time.perf_counter() - t0) * 1000
        closed = stream.wait_closed(stop_timeout_s)
        return result, before_stop, stop_wall_ms, max_lag_ms, closed
    finally:
        stream.cancel()
        stream.wait_closed(stop_timeout_s)


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]

    def quantile(field, q):
        values = [r[field] for r in ok if isinstance(r.get(field), (int, float))]
        return round(float(np.percentile(values, q)), 3) if values else None

    return {
        "attempted": len(rows),
        "completed": len(ok),
        "statuses": dict(Counter(r.get("status", "failed") for r in rows)),
        "stop_to_returned_text_ms_p50": quantile("stop_wall_ms", 50),
        "stop_to_returned_text_ms_p95": quantile("stop_wall_ms", 95),
        "final_audio_s_p50": quantile("final_audio_s", 50),
        "committed_before_stop_fraction_p50": quantile("committed_fraction", 50),
        "window_languages": dict(
            Counter(code for r in ok for code in r.get("window_languages", []))
        ),
        "all_native_workers_closed": all(r.get("native_worker_closed", False) for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", default=r"D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl"
    )
    parser.add_argument("--out", default=r"D:\contextvoice-data\runs\s3-v-stream\replay")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--per-language", type=int, default=3)
    parser.add_argument("--min-seconds", type=float, default=12)
    parser.add_argument("--max-seconds", type=float, default=45)
    parser.add_argument("--chunk-seconds", type=float, default=3)
    parser.add_argument("--capture-chunk-seconds", type=float, default=0.1)
    parser.add_argument("--stop-timeout", type=float, default=20)
    parser.add_argument("--warm-timeout", type=float, default=90)
    parser.add_argument("--wall-budget", type=float, default=180)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--language", choices=["auto", "en", "nl"], default="auto")
    args = parser.parse_args()
    if args.per_language < 1:
        parser.error("per-language must be positive")
    for value in (
        args.min_seconds,
        args.max_seconds,
        args.capture_chunk_seconds,
        args.stop_timeout,
        args.warm_timeout,
        args.wall_budget,
    ):
        if not math.isfinite(value) or value <= 0:
            parser.error("time limits must be finite and positive")
    config = StreamingConfig(chunk_s=args.chunk_seconds, max_audio_s=max(120, args.max_seconds))
    manifest, out = on_data_drive(args.manifest), on_data_drive(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = select_rows(
        manifest,
        split=args.split,
        per_language=args.per_language,
        min_s=args.min_seconds,
        max_s=args.max_seconds,
    )
    if args.language == "en":
        rows = [r for r in rows if r["replay_language_group"] == "english"]
    results = []
    cohort_started = time.perf_counter()
    engine = ReplayWhisper(
        device=args.device,
        language=None if args.language == "auto" else args.language,
        local_files_only=True,
        lock_timeout=10,
    )
    process_path = out / "process.json"
    process_path.write_text(
        json.dumps({"pid": os.getpid(), "stage": "warming", "owned_gpu_session": True}),
        encoding="utf-8",
    )
    with (
        StreamingModelWorker(engine) as warm_owner,
        (out / "records.jsonl").open("w", encoding="utf-8") as destination,
    ):
        startup = warm_owner.warmup(args.warm_timeout)
        process_path.write_text(
            json.dumps({"pid": os.getpid(), "stage": "measuring", "owned_gpu_session": True}),
            encoding="utf-8",
        )
        for row in rows:
            record = {
                "id": row["id"],
                "engine": "whisper_incremental_local",
                "arm": f"whisper_incremental_{args.language}_raw",
                "engine_family": "whisper",
                "reference_exclude_families": ["whisper"],
                "path": "paced_local_auto_raw",
                "split": row.get("split"),
                "language_group": row["replay_language_group"],
                "language_source": row["replay_language_source"],
                "asr_language": args.language,
                "label_kind": "none_latency_only",
            }
            try:
                if (
                    time.perf_counter() - cohort_started + row["duration_s"] + args.stop_timeout
                    > args.wall_budget
                ):
                    record.update(
                        status="skipped", issue="slot_wall_budget", native_worker_closed=True
                    )
                    destination.write(json.dumps(record) + "\n")
                    results.append(record)
                    continue
                audio_path = on_data_drive(manifest.parent / row["audio"])
                raw, sr = sf.read(audio_path, dtype="float32")
                samples = as_mono16k(raw, sr)
                engine.detected_languages.clear()
                result, snap, stop_ms, lag_ms, closed = replay(
                    samples, warm_owner, config, args.capture_chunk_seconds, args.stop_timeout
                )
                record.update(
                    status="ok" if result.status == "complete" else "failed",
                    stream_status=result.status,
                    output=result.text,
                    text=result.text,
                    raw_text=result.raw_text,
                    duration_s=len(samples) / SAMPLE_RATE,
                    stop_wall_ms=stop_ms,
                    stop_latency_ms=result.stop_latency_ms,
                    client_latency_ms=stop_ms,
                    latency_kind="paced_replay_last_sample_to_local_text",
                    capture_lag_ms=lag_ms,
                    native_worker_closed=closed,
                    committed_fraction=snap.committed_s / max(snap.received_s, 0.001),
                    final_audio_s=result.metrics["final_audio_s"],
                    metrics=result.metrics,
                    issues=result.issues,
                    window_languages=list(engine.detected_languages),
                )
            except Exception as error:  # noqa: BLE001 - aggregate code only, private errors stay hidden
                record.update(status="failed", issue="replay_error:" + type(error).__name__)
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")
            destination.flush()
            results.append(record)
            # No ids, paths, ASR text, input text or exception messages on stdout.
            print(
                json.dumps(
                    {
                        "attempted": len(results),
                        "completed": sum(r["status"] == "ok" for r in results),
                    }
                ),
                flush=True,
            )
            if record.get("native_worker_closed") is False:
                break  # Do not create a second GPU owner while native inference drains.
    model_closed = warm_owner.close(args.warm_timeout)
    process_path.write_text(
        json.dumps(
            {
                "pid": os.getpid(),
                "stage": "finished",
                "owned_gpu_session": False,
                "model_worker_closed": model_closed,
            }
        ),
        encoding="utf-8",
    )
    summary = {
        "measurement": "real_recording_paced_replay_component_last_sample_to_local_text",
        "physical_microphone": "not_measured",
        "composer_editable": "not_measured",
        "correction": "none",
        "cloud_calls": 0,
        "concurrency": 1,
        "startup": startup,
        "cohort_wall_s": time.perf_counter() - cohort_started,
        "model_worker_closed_after_cohort": model_closed,
        "selected_count": len(rows),
        "language": args.language,
        "config": asdict(config),
        "split": args.split,
        "selection": "id_order_first_n_per_unchecked_baseline_language_stratum_duration_filter",
        "accuracy": "not_measured_no_reference_or_gold",
        "overall": summarize(results),
        "strata": {
            group: summarize([r for r in results if r["language_group"] == group])
            for group in ("english", "dutch_mixed", "uncertain")
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
