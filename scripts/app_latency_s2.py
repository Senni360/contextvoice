"""Small fresh-process cold/eager-warm latency benchmark; no LLM or network calls.

Run with worktree PYTHONPATH and CONTEXTVOICE_ENV. All outputs go under D:.
The GPU lease is nonblocking, held only during active measurement, and released
on the model-owning worker thread. Default clips are exposed synthetic DEV audio.
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import socket
import subprocess
import sys
import threading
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
            print(f"{args.mode}: {args.device} request window acquired", flush=True)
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
                print(f"{args.mode}: request {index + 1}/{args.requests}", flush=True)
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
                args.output.write_text(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "outcome": "running",
                            "completed": len(records),
                            "rows": records,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            return {
                "mode": args.mode,
                "asr": args.asr,
                "device": args.device,
                "fusion": args.fusion,
                "model_lifetime": "retained CPU backend after first request"
                if args.device == "cpu"
                else "retained GPU session"
                if args.mode == "warm"
                else "per-request GPU backend",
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


def measure_http(args):
    """Real loopback HTTP against the merged server, with this branch's pipeline."""
    import importlib.util

    import httpx
    import uvicorn
    from filelock import Timeout

    from contextvoice.app.pipeline import PipelineOptions, create_pipeline
    from contextvoice.util import gpu_lock

    # Loading the merged server/collectors is read-only, including bytecode.
    sys.dont_write_bytecode = True
    source = Path(args.server_source).resolve()
    if not source.is_file():
        raise ValueError("Provide the merged server.py path with --server-source")
    import contextvoice.context

    contextvoice.context.__path__.append(str(source.parents[1] / "context"))
    name = "contextvoice.app._latency_merged_server"
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    pipeline = create_pipeline(
        PipelineOptions(
            asr=args.asr,
            device=args.device,
            fusion=args.fusion,
            keep_model_loaded=args.mode == "warm",
        )
    )
    app = module.create_app(
        pipeline, warmup=args.mode == "warm", follow_t3=args.follow_t3, t3_thread=args.t3_thread
    )
    worker = app.state.worker
    worker.close_pipeline = True
    precollect_ms = None
    if args.precollect:
        t0 = time.perf_counter()
        worker.call("prepare_context", repo=args.repo)
        precollect_ms = (time.perf_counter() - t0) * 1000
    lease = gpu_lock(timeout=0) if pipeline.use_gpu_lock else None
    leased = [False]
    original_close = pipeline.close

    def enter():
        if lease is not None:
            lease.__enter__()
            leased[0] = True

    def close():
        try:
            original_close()
        finally:
            if leased[0]:
                leased[0] = False
                lease.__exit__(None, None, None)

    pipeline.latency_enter = enter
    pipeline.close = close
    try:
        worker.call("latency_enter")
    except Timeout:
        worker.close()
        return {
            "mode": args.mode,
            "outcome": "gpu_busy",
            "completed": 0,
            "closed": True,
            "spend_usd": 0,
        }
    paths = audio_paths(args)
    bodies = [path.read_bytes() for path in paths]
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    started = time.perf_counter()
    records = []
    thread.start()
    try:
        while not server.started:
            if not thread.is_alive() or time.perf_counter() - started > args.max_seconds:
                raise RuntimeError("HTTP service failed to finish startup in the window")
            time.sleep(0.05)
        ready_ms = (time.perf_counter() - started) * 1000
        with httpx.Client(base_url=url, timeout=args.max_seconds, trust_env=False) as client:
            for index in range(args.requests):
                if time.perf_counter() - started >= args.max_seconds:
                    break
                print(f"{args.mode}: HTTP request {index + 1}/{args.requests}", flush=True)
                t0 = time.perf_counter()
                response = client.post(
                    "/transcribe",
                    content=bodies[index % len(bodies)],
                    headers={"Content-Type": "audio/wav"},
                    params={
                        "repo": args.repo,
                        "refresh_context": index >= max(1, args.requests - 2),
                    },
                )
                elapsed = (time.perf_counter() - t0) * 1000
                if response.status_code != 200:
                    raise RuntimeError(f"HTTP measurement failed (status {response.status_code})")
                payload = response.json()
                timings = payload["timings_ms"]
                metadata = payload.get("context_metadata", {})
                records.append(
                    {
                        "index": index,
                        "fresh_asr": True,
                        "request_wall_ms": elapsed,
                        "asr_ms": timings["asr"],
                        "context_ms": timings.get("context", 0) + timings.get("t3_context", 0),
                        "pipeline_ms": timings["total"],
                        "stages_ms": timings,
                        "context_status": payload["stage_status"].get("context"),
                        "live_context_status": metadata.get("status"),
                        "live_terms": metadata.get("term_count"),
                        "thread_id": metadata.get("thread_id"),
                        "terms": len(payload["context"]["terms"]),
                        "forced_refresh": index >= max(1, args.requests - 2),
                    }
                )
                args.output.write_text(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "outcome": "running",
                            "completed": len(records),
                            "rows": records,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        if thread.is_alive():
            raise RuntimeError(
                "HTTP service did not drain; parent watchdog will release the process"
            )
        if worker.residency["state"] != "closed":
            worker.close()
        sock.close()
    return {
        "mode": args.mode,
        "asr": args.asr,
        "device": args.device,
        "transport": "real loopback HTTP",
        "server_source": str(source),
        "pipeline_scope": "s2-latency worktree pipeline/worker; merged server and T3 collectors",
        "follow_t3": args.follow_t3,
        "context_prepare_before_startup_ms": precollect_ms,
        "audio": [str(path) for path in paths],
        "audio_scope": "exposed synthetic DEV"
        if not args.audio
        else "explicit input; repeated fresh ASR",
        "startup_ready_ms": ready_ms,
        "requested": args.requests,
        "completed": len(records),
        "rows": records,
        "all_requests": summarize(records),
        "closed": worker.residency["state"] == "closed",
        "scope": "Fresh HTTP upload, WAV decode, live T3 snapshot + repo context, normalization, "
        "ASR, fusion, JSON and HTTP response. No cloud/LLM or microphone.",
        "window_seconds": time.perf_counter() - started,
        "spend_usd": 0,
    }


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
    parser.add_argument("--debug-stacks", action="store_true")
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--precollect", action="store_true")
    parser.add_argument("--follow-t3", action="store_true")
    parser.add_argument("--t3-thread")
    parser.add_argument(
        "--server-source", default=r"C:\Users\senni\contextvoice\src\contextvoice\app\server.py"
    )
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
            if args.debug_stacks:
                command.append("--debug-stacks")
            if args.http:
                command.extend(["--http", "--server-source", args.server_source])
            if args.precollect:
                command.append("--precollect")
            if args.follow_t3:
                command.append("--follow-t3")
            if args.t3_thread:
                command.extend(["--t3-thread", args.t3_thread])
            launched = time.perf_counter()
            process = subprocess.Popen(command)
            try:
                code = process.wait(timeout=args.max_seconds + 30)
            except subprocess.TimeoutExpired:
                # Windows venv launchers spawn a real interpreter child. Kill
                # only this benchmark's tree so its CUDA handles/lock are freed.
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    process.kill()
                process.wait()
                partial = json.loads(child_output.read_text()) if child_output.exists() else {}
                partial.update(
                    outcome="native_timeout", mode=mode, closed_via_process_exit=True, spend_usd=0
                )
                child_output.write_text(json.dumps(partial, indent=2), encoding="utf-8")
                code = 0
            if code:
                raise subprocess.CalledProcessError(code, command)
            results[mode] = json.loads(child_output.read_text(encoding="utf-8"))
            results[mode]["process_wall_ms"] = (time.perf_counter() - launched) * 1000
        result = {"fresh_process_per_mode": True, "results": results}
    else:
        if args.debug_stacks:
            with output.with_suffix(".stack.txt").open("w", encoding="utf-8") as stack:
                faulthandler.dump_traceback_later(30, file=stack)
                try:
                    result = (measure_http if args.http else measure)(args)
                finally:
                    faulthandler.cancel_dump_traceback_later()
        else:
            result = (measure_http if args.http else measure)(args)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Latency evidence: {output}")


if __name__ == "__main__":
    main()
