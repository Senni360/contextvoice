"""Paced real-audio local ASR + guarded tail correction, without composer UI.

One real clip at a time, auto language, no ASR hints. This measures Stop to
returned final text, NOT editable-composer latency or a physical microphone.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from dataclasses import asdict

import httpx
import soundfile as sf
from latency_fast_benchmark import percentile, private_path, read_jsonl

from contextvoice.app.streaming import StreamingConfig, StreamingSession
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.resolve.incremental import IncrementalConfig, StreamingCorrector
from contextvoice.types import ContextBundle, Term, as_mono16k


class UnhintedEngine:
    """ASR sees audio alone; prior context is reserved for the text resolver."""
    def __init__(self, engine):
        self.engine = engine

    def session(self):
        # Whisper's session owns contextvoice.util.gpu_lock on its worker thread.
        session = getattr(self.engine, "session", None)
        return session() if callable(session) else contextlib.nullcontext()

    def transcribe(self, audio, ctx=None):
        return self.engine.transcribe(audio, None)


def select(items, limit, max_duration):
    groups = {}
    for item in sorted(items, key=lambda r: r["id"]):
        if item.get("split") != "dev" or not 5 <= item.get("duration_s", 0) <= max_duration:
            continue
        key = (item.get("language", "undetermined"), item.get("context_provenance", {}).get("message_count", 0) > 0)
        groups.setdefault(key, []).append(item)
    selected = []
    while groups and len(selected) < limit:
        for key in sorted(groups):
            selected.append(groups[key].pop(0))
            if not groups[key]:
                del groups[key]
            if len(selected) == limit:
                break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=r"D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--max-duration", type=float, default=20)
    parser.add_argument("--model", default="google/gemini-3.1-flash-lite")
    parser.add_argument("--provider")
    parser.add_argument("--cache-prefix", action="store_true")
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--stop-timeout", type=float, default=30)
    parser.add_argument("--cold-model", action="store_true", help="Include per-clip cold model startup; default warms one bounded cohort owner")
    parser.add_argument("--max-wall", type=float, default=120, help="Bounded GPU cohort wall budget, including startup")
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error("explicit --allow-cloud required")
    if args.limit < 1 or args.max_duration < 5 or args.max_wall <= 0:
        parser.error("invalid clip selection limits")
    output = private_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "records.jsonl").exists():
        parser.error("choose a fresh output directory")
    manifest = private_path(args.manifest)
    selected = select(read_jsonl(manifest), args.limit, args.max_duration)
    if not selected:
        parser.error("no eligible dev clips")
    config = IncrementalConfig(model=args.model, provider=args.provider, cache_prefix=args.cache_prefix)
    policy = {"ids": [r["id"] for r in selected], "config": asdict(config), "asr_language": "auto",
              "asr_hints": False, "paced_replay": True, "physical_mic": False, "composer_delivery": False}
    policy["cold_model"] = args.cold_model
    (output / "selection.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
    records = []
    cohort_started = time.perf_counter()
    startup_ms = None
    (output / "process.json").write_text(json.dumps({"pid": os.getpid(), "state": "starting",
                                                    "gpu_session_requested": args.device == "cuda"}), encoding="utf-8")
    with httpx.Client() as client, contextlib.ExitStack() as resources:
        warm_engine = None
        if not args.cold_model:
            try:
                from contextvoice.app.streaming import StreamingModelWorker
            except ImportError:
                raise SystemExit("Requires reviewed StreamingModelWorker on main; merge authorized main first") from None
            owner = resources.enter_context(StreamingModelWorker(WhisperEngine(
                device=args.device, language=None, local_files_only=True, lock_timeout=15)))
            (output / "process.json").write_text(json.dumps({"pid": os.getpid(), "state": "warming_model",
                                                            "gpu_session_requested": args.device == "cuda"}), encoding="utf-8")
            startup_ms = owner.warmup(timeout_s=90)["startup_ms"]
            warm_engine = UnhintedEngine(owner)
            (output / "process.json").write_text(json.dumps({"pid": os.getpid(), "state": "paced_replay",
                                                            "startup_ms": startup_ms}), encoding="utf-8")
        for item in selected:
            if time.perf_counter() - cohort_started >= args.max_wall:
                break
            started = time.perf_counter()
            samples, sr = sf.read(private_path(manifest.parent / item["audio"]), dtype="float32")
            audio = as_mono16k(samples, sr)
            read_ms = (time.perf_counter() - started) * 1000
            context = json.loads(private_path(manifest.parent / "contexts" / (item["context_id"] + ".json")).read_text(encoding="utf-8-sig"))
            has_context = item.get("context_provenance", {}).get("message_count", 0) > 0
            ctx = (ContextBundle(summary=context.get("summary", ""), snippets=context.get("snippets", []),
                                 terms=[Term(**{k: v for k, v in t.items() if k in Term.__dataclass_fields__}) for t in context.get("terms", [])])
                   if has_context else ContextBundle())
            engine = warm_engine or UnhintedEngine(WhisperEngine(device=args.device, language=None,
                                                                local_files_only=True, lock_timeout=15))
            calls = []
            with StreamingCorrector(ctx, allow_cloud=True, config=config, http_client=client) as corrector:
                def correct(transcript, callback_ctx, prefix, final, *, calls=calls):
                    text = corrector(transcript, callback_ctx, prefix, final)
                    result = corrector.last_result
                    calls.append({"final": final, "input_chars": len(transcript.text),
                                  "prefix_chars": len(prefix), "status": result.status,
                                  "latency_ms": result.latency_ms, "request_latency_ms": result.request_latency_ms,
                                  "cost_usd": result.cost_usd, "cached_tokens": result.cached_tokens,
                                  "provider": result.provider})
                    return text
                session = StreamingSession(engine, ctx, correct=correct,
                                           config=StreamingConfig(idle_timeout_s=40))
                try:
                    tick = time.perf_counter()
                    step = 3200  # 200 ms audio arrival, no post-recording drain before Stop.
                    for begin in range(0, len(audio), step):
                        session.push(audio[begin:begin + step])
                        deadline = tick + min(begin + step, len(audio)) / 16000
                        remaining = deadline - time.perf_counter()
                        if remaining > 0:
                            time.sleep(remaining)
                    before_stop = session.snapshot()
                    stop_started = time.perf_counter()
                    result = session.stop(timeout_s=args.stop_timeout)
                    stop_wall = (time.perf_counter() - stop_started) * 1000
                finally:
                    session.cancel()
                    drained = session.wait_closed(timeout_s=45)
                if not drained:
                    raise RuntimeError("stream worker did not drain; stop replay without new GPU job")
            row = {"id": item["id"], "arm": f"fast-stream:{args.model}:{args.device}", "split": "dev",
                   "engine_family": args.model.split("/")[0],
                   "reference_exclude_families": ["whisper", args.model.split("/")[0]],
                   "derived": True, "reference_vote": False, "hints": has_context,
                   "label_tier": "pending_silver", "status": "ok" if result.status == "complete" else "failed",
                   "text": result.text, "raw_text": result.raw_text,
                   "language": item.get("language", "undetermined"), "has_prior_context": has_context,
                   "duration_s": len(audio) / 16000, "audio_read_resample_ms": read_ms,
                   "startup_ms": startup_ms, "cold_model": args.cold_model,
                   "client_latency_ms": stop_wall, "stop_to_returned_text_ms": stop_wall,
                   "stream_stop_latency_ms": result.stop_latency_ms,
                   "latency_kind": "paced_real_audio_Stop_to_returned_text_not_composer",
                   "stable_chars_before_stop": len(before_stop.stable_text),
                   "provisional_chars_before_stop": len(before_stop.provisional_text),
                   "metrics": result.metrics, "issues": list(result.issues), "calls": calls,
                   "cost_usd": sum(c["cost_usd"] for c in calls),
                   "metadata": {"asr_language": "auto", "asr_hints": False, "gpu_lock": "WhisperEngine.session worker lease",
                                "device_requested": args.device,
                                "worker_drained": drained,
                                "physical_microphone": False, "composer_delivery": False}}
            records.append(row)
            with (output / "records.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary = {"n": len(records), "failures": sum(r["status"] != "ok" for r in records),
                       "all_attempt_completion_p50_ms": percentile([r["stop_to_returned_text_ms"] for r in records], .5),
                       "all_attempt_completion_p95_ms": percentile([r["stop_to_returned_text_ms"] for r in records], .95),
                       "successful_stop_returned_p50_ms": percentile([r["stop_to_returned_text_ms"] for r in records if r["status"] == "ok"], .5),
                       "successful_stop_returned_p95_ms": percentile([r["stop_to_returned_text_ms"] for r in records if r["status"] == "ok"], .95),
                       "pre_stop_commit_n": sum(r["stable_chars_before_stop"] > 0 for r in records),
                       "cost_usd": sum(r["cost_usd"] for r in records),
                       "language_strata": {language: {"n": sum(r["language"] == language for r in records),
                            "stop_returned_p50_ms": percentile([r["stop_to_returned_text_ms"] for r in records if r["language"] == language], .5)}
                            for language in sorted({r["language"] for r in records})},
                       "scope": "paced real audio; Stop to returned text; no composer or physical mic",
                       "accuracy": "not measured; no gold; silver needs leave-whisper-and-correction-family-out"}
            (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary), flush=True)
    (output / "process.json").write_text(json.dumps({"pid": os.getpid(), "state": "closed",
                                                    "retained_gpu_sessions": 0}), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - prevent private provider/native errors escaping
        raise SystemExit("paced replay failed; inspect aggregate artifacts only") from None
