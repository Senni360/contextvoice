"""Small fresh-process cold/eager-warm latency benchmark; no LLM or network calls.

Run with worktree PYTHONPATH and CONTEXTVOICE_ENV. All outputs go under D:.
The GPU lease is nonblocking, held only during active measurement, and released
on the model-owning worker thread. Default clips are exposed synthetic DEV audio.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BOOT = time.perf_counter()
DATA = Path(r"D:\contextvoice-data")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def summarize(rows):
    import numpy as np

    return (
        {
            "n": len(rows),
            **{
                field: {
                    "p50": float(np.percentile([r[field] for r in rows], 50)),
                    "p95": float(np.percentile([r[field] for r in rows], 95)),
                }
                for field in ("request_wall_ms", "context_ms", "asr_ms", "pipeline_ms")
            },
        }
        if rows
        else {"n": 0}
    )


def audio_paths(args):
    if args.audio:
        return [Path(p) for p in args.audio]
    directory = DATA / "datasets/synth-coding-pilot"
    rows = [json.loads(line) for line in (directory / "manifest.jsonl").read_text().splitlines()]
    return [directory / row["audio"] for row in rows if row.get("split") == "dev"][: args.requests]


def measure(args):
    from filelock import Timeout

    from contextvoice.app.pipeline import PipelineOptions, create_pipeline, read_audio
    from contextvoice.app.worker import PipelineWorker
    from contextvoice.util import gpu_lock

    paths = audio_paths(args)
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("Provide existing benchmark audio")
    options = PipelineOptions(
        asr=args.asr, device=args.device, fusion=args.fusion, keep_model_loaded=args.mode == "warm"
    )
    pipeline = create_pipeline(options)

    # Keep the entire short benchmark on the worker's lock-owning thread. Engine
    # sessions and per-request gpu_lock are safely reentrant on that same thread.
    def benchmark():
        from contextlib import nullcontext

        with gpu_lock(timeout=0) if pipeline.use_gpu_lock else nullcontext():
            started = time.perf_counter()
            startup_ms = (started - BOOT) * 1000
            warmup = None
            if args.mode == "warm":
                audio, rate = read_audio(paths[0])
                warmup = pipeline.warmup(repo=args.repo, audio=audio, sample_rate=rate)
            records = []
            # The last two warm requests force full context collection, so the
            # report shows both prepared context and fresh collection explicitly.
            for index in range(args.requests):
                if time.perf_counter() - started >= args.max_seconds:
                    break
                path = paths[index % len(paths)]
                refresh = args.mode == "warm" and index >= max(1, args.requests - 2)
                t0 = time.perf_counter()
                result = pipeline.transcribe_file(path, repo=args.repo, refresh_context=refresh)
                records.append(
                    {
                        "index": index,
                        "audio": str(path),
                        "fresh_asr": True,
                        "context_status": result.stage_status["context"],
                        "terms": len(result.context.terms),
                        "request_wall_ms": (time.perf_counter() - t0) * 1000,
                        "context_ms": result.timings_ms["context"],
                        "asr_ms": result.timings_ms["asr"],
                        "pipeline_ms": result.timings_ms["total"],
                        "stages_ms": result.timings_ms,
                    }
                )
            return {
                "mode": args.mode,
                "asr": args.asr,
                "device": args.device,
                "fusion": args.fusion,
                "repo": str(Path(args.repo).absolute()),
                "startup_to_worker_ms": startup_ms,
                "warmup": warmup,
                "scope": "Fresh file decode, normalization, context lookup/collection, ASR and fusion; "
                "no transcript replay, HTTP transport, microphone, cloud or LLM.",
                "audio_scope": "exposed synthetic DEV" if not args.audio else "user-provided audio",
                "requested": args.requests,
                "completed": len(records),
                "window_seconds": time.perf_counter() - started,
                "rows": records,
                "all_requests": summarize(records),
                "first_request": records[0] if records else None,
                "steady_context": summarize([r for r in records if r["context_status"] == "hit"]),
                "full_context": summarize([r for r in records if r["context_status"] != "hit"]),
                "spend_usd": 0,
            }

    pipeline.benchmark = benchmark
    worker = PipelineWorker(pipeline)
    try:
        try:
            result = worker.call("benchmark")
        except Timeout:
            result = {
                "mode": args.mode,
                "outcome": "gpu_busy",
                "completed": 0,
                "requested": args.requests,
                "spend_usd": 0,
            }
    finally:
        worker.close()
    result["closed"] = worker.residency["state"] == "closed"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["both", "cold", "warm"], default="both")
    parser.add_argument("--asr", choices=["whisper", "parakeet"], default="whisper")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--fusion", choices=["auto", "none"], default="auto")
    parser.add_argument("--repo", default=str(Path.cwd()))
    parser.add_argument("--audio", action="append")
    parser.add_argument("--requests", type=int, default=6)
    parser.add_argument("--max-seconds", type=float, default=180)
    parser.add_argument("--output", type=Path, default=DATA / "runs/s2-latency/latency.json")
    args = parser.parse_args()
    if not 3 <= args.requests <= 20 or not 0 < args.max_seconds <= 300:
        parser.error("Use 3..20 requests and a window of at most 300 seconds")
    output = args.output.resolve()
    if not output.is_relative_to(DATA.resolve()):
        parser.error("Evidence must be under D:\\contextvoice-data")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "both":
        results = {}
        for mode in ("cold", "warm"):
            child_output = output.with_name(output.stem + f"-{mode}.json")
            command = [
                sys.executable,
                str(Path(__file__).absolute()),
                "--mode",
                mode,
                "--asr",
                args.asr,
                "--device",
                args.device,
                "--fusion",
                args.fusion,
                "--repo",
                args.repo,
                "--requests",
                str(args.requests),
                "--max-seconds",
                str(args.max_seconds),
                "--output",
                str(child_output),
            ]
            for path in args.audio or []:
                command.extend(["--audio", path])
            launched = time.perf_counter()
            subprocess.run(command, check=True)
            results[mode] = json.loads(child_output.read_text(encoding="utf-8"))
            results[mode]["process_wall_ms"] = (time.perf_counter() - launched) * 1000
        result = {"fresh_process_per_mode": True, "results": results}
    else:
        result = measure(args)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Latency evidence: {output}")


if __name__ == "__main__":
    main()
