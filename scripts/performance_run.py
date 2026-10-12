"""Bounded offline app benchmark. Run each configuration in a fresh process."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import socket
import subprocess
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from performance_protocol import (
    OUTPUT,
    load_selection,
    output_path,
    require_gpu_authorization,
    sha256,
    summarize,
)

STARTED = time.perf_counter()
ROOT = Path("D:/contextvoice-data")


def TinyWhisper(device="cpu"):
    from contextvoice.asr import WhisperEngine

    if device != "cpu":
        raise ValueError("Tiny is CPU smoke only")
    snapshots = ROOT / "models/faster-whisper/models--Systran--faster-whisper-tiny.en/snapshots"
    model = next(path for path in sorted(snapshots.iterdir()) if (path / "model.bin").is_file())
    return WhisperEngine(
        model=str(model), device="cpu", local_files_only=True, max_context_terms=16, beam_size=1
    )


def rss():
    """Windows working set / process peak without another runtime dependency."""
    if os.name != "nt":
        return {"rss_bytes": None, "peak_rss_bytes": None}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t)
            for name in (
                "PeakWorkingSetSize",
                "WorkingSetSize",
                "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage",
                "QuotaPeakNonPagedPoolUsage",
                "QuotaNonPagedPoolUsage",
                "PagefileUsage",
                "PeakPagefileUsage",
            )
        ]

    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(
        kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"rss_bytes": counters.WorkingSetSize, "peak_rss_bytes": counters.PeakWorkingSetSize}


def gpu_memory():
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=True,
    )
    return [
        dict(zip(("index", "used_mib", "total_mib"), map(int, line.split(",")), strict=True))
        for line in result.stdout.strip().splitlines()
    ]


class MemorySampler:
    def __init__(self, device):
        self.device = device
        self.stop = threading.Event()
        self.samples = []
        self.error_types = set()
        self.thread = threading.Thread(target=self.run, name="performance-memory", daemon=True)

    def sample(self):
        sample = {"elapsed_ms": (time.perf_counter() - STARTED) * 1000, **rss()}
        if self.device != "cpu":
            sample["device_wide_gpu"] = gpu_memory()
        self.samples.append(sample)

    def run(self):
        while not self.stop.is_set():
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001 - preserve sampling failure type only
                self.error_types.add(type(exc).__name__)
            self.stop.wait(0.1 if self.device != "cpu" else 0.02)

    def close(self):
        self.stop.set()
        self.thread.join(6)
        self.sample()
        return {
            "samples": self.samples,
            "errors": sorted(self.error_types),
            "sampled_peak_rss_bytes": max(
                (sample["rss_bytes"] or 0 for sample in self.samples), default=0
            ),
            "scope": "current process RSS; GPU is device-wide, includes other processes",
        }


def build_pipeline(args):
    from contextvoice.app.pipeline import Pipeline, PipelineOptions
    from contextvoice.asr import ParakeetEngine, WhisperEngine
    from contextvoice.util import gpu_lock

    class MeasuredPipeline(Pipeline):
        """Injected ASR remains benchmark-owned; lifetime calls run on app worker."""

        def begin_batch(self):
            self.batch = contextlib.ExitStack()
            if args.device != "cpu":
                self.batch.enter_context(gpu_lock(timeout=getattr(args, "gpu_lock_timeout", 30)))
            return threading.get_ident()

        def prepare_model(self):
            started = time.perf_counter()
            self.batch.enter_context(self.asr.session())
            return (time.perf_counter() - started) * 1000

        def end_batch(self):
            # Close owned models before giving the next worker the GPU lock.
            self.asr.close()
            if getattr(self, "batch", None):
                self.batch.close()
                self.batch = None
            self.clear_context()
            return {"thread_id": threading.get_ident(), "loaded": self.asr.loaded}

        def model_state(self):
            return {
                "loaded": self.asr.loaded,
                "thread_id": threading.get_ident(),
                "lifetime_events": list(self.lifetime_events),
            }

        def reset_lifetime_events(self):
            self.lifetime_events.clear()

        def close(self):
            self.end_batch()
            super().close()

    if args.engine == "tiny":
        engine = TinyWhisper(args.device)
    elif args.engine == "whisper":
        engine = WhisperEngine(
            device=args.device,
            compute_type=args.compute_type,
            beam_size=args.beam,
            max_context_terms=16,
            local_files_only=True,
        )
    else:
        engine = ParakeetEngine(device=args.device)
    pipeline = MeasuredPipeline(
        engine,
        options=PipelineOptions(
            asr=args.engine, device=args.device, fusion=args.fusion, context_max_age=3600
        ),
        auto_fusion=args.fusion == "auto",
        use_gpu_lock=args.device != "cpu",
    )
    pipeline.lifetime_events = []
    for name in ("_load_backend", "_release"):
        original = getattr(engine, name, None)
        if original is None:
            continue

        def timed(*positional, _original=original, _name=name, **kwargs):
            started = time.perf_counter()
            try:
                return _original(*positional, **kwargs)
            finally:
                pipeline.lifetime_events.append(
                    {
                        "operation": _name,
                        "wall_ms": (time.perf_counter() - started) * 1000,
                        "thread_id": threading.get_ident(),
                    }
                )

        setattr(engine, name, timed)
    return pipeline


def record(row, payload, wall_ms, phase, mode, preparation_ms=None):
    from contextvoice.eval.metrics import score_text

    quality = score_text(
        row["text"],
        payload["text"],
        row["target_terms"],
        [term["text"] for term in payload["context"]["terms"]],
    )
    return {
        "id": row["id"],
        "speaker": row["speaker"],
        "duration_seconds": row["duration_seconds"],
        "phase": phase,
        "context_mode": mode,
        "wall_ms": wall_ms,
        "context_preparation_ms": preparation_ms,
        "text": payload["text"],
        "quality": quality.to_dict(),
        "timings_ms": payload["timings_ms"],
        "stage_status": payload["stage_status"],
        "warnings": payload["warnings"],
        "context_sha256": hashlib.sha256(
            json.dumps(payload["context"], sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest(),
    }


def run(args, report):
    from contextvoice.app.worker import PipelineWorker

    clips = load_selection(args.selection)["clips"]
    if args.smoke_count:
        # Prefix only; this cannot substitute for the full frozen release DEV batch.
        clips = clips[: args.smoke_count]
    report["clips"] = [row["id"] for row in clips]
    pipeline = build_pipeline(args)
    report["model_path"] = str(getattr(pipeline.asr, "model_dir", ""))
    report["model_setting"] = str(getattr(pipeline.asr, "model", ""))
    report["context_repositories"] = {}
    for context_id in sorted({row["context_id"] for row in clips}):
        repo = ROOT / "repos" / context_id.removeprefix("repo-")
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()
        report["context_repositories"][context_id] = {"head": head, "dirty": bool(dirty)}
    worker = PipelineWorker(pipeline)
    server = listener = thread = client = None
    end_batch = False
    try:
        if args.transport == "http":
            import httpx
            import uvicorn

            from contextvoice.app.server import create_app

            # Factory owns its own worker, so discard the unused Pipeline worker first.
            worker.close_pipeline = False
            worker.close()
            api = create_app(pipeline=pipeline)
            worker = api.state.worker
            worker.close_pipeline = True
            listener = socket.socket()
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(
                uvicorn.Config(api, host="127.0.0.1", log_level="error", access_log=False)
            )
            thread = threading.Thread(
                target=server.run, kwargs={"sockets": [listener]}, daemon=True
            )
            thread.start()
            deadline = time.monotonic() + 20
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Loopback startup failed")
                time.sleep(0.01)
            client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=180, trust_env=False)
            client.get("/health").raise_for_status()
            report["health_ready_ms"] = (time.perf_counter() - STARTED) * 1000
            report["health_is_model_ready"] = False
        report["worker_thread"] = worker.call("begin_batch")
        end_batch = True
        report["harness_ready_ms"] = (time.perf_counter() - STARTED) * 1000
        if args.lifetime == "session":
            report["model_session_load_ms"] = worker.call("prepare_model")
        records = report["records"]
        deadline = time.monotonic() + args.max_seconds
        for repeat in range(args.repeats):
            for mode in args.context_modes:
                for row in clips:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Bounded batch elapsed limit exceeded between requests")
                    require_gpu_authorization(args.device)
                    repo = ROOT / "repos" / row["context_id"].removeprefix("repo-")
                    preparation = None
                    context = None
                    if mode != "fresh":
                        start = time.perf_counter()
                        if client:
                            response = client.post("/context/refresh", params={"repo": str(repo)})
                            response.raise_for_status()
                        else:
                            context, _ = worker.call("prepare_context", repo=repo, refresh=True)
                        preparation = (time.perf_counter() - start) * 1000
                    worker.call("reset_lifetime_events")
                    start = time.perf_counter()
                    if client:
                        response = client.post(
                            "/transcribe",
                            params={"repo": str(repo), "refresh_context": mode == "fresh"},
                            content=Path(row["audio_path"]).read_bytes(),
                            headers={"Content-Type": "audio/wav"},
                        )
                        response.raise_for_status()
                        payload = response.json()
                    else:
                        kwargs = {"repo": repo, "refresh_context": mode == "fresh"}
                        if mode == "provided":
                            kwargs = {"ctx": context}
                        result = worker.call("transcribe_file", row["audio_path"], **kwargs)
                        # Include JSON serialization in the end-to-end measure.
                        payload = json.loads(result.format("json"))
                    wall = (time.perf_counter() - start) * 1000
                    if mode == "cached" and payload["stage_status"]["context"] != "hit":
                        raise RuntimeError("Cached measurement was not a real cache hit")
                    phase = "first_request" if not records else "subsequent_request"
                    entry = record(row, payload, wall, phase, mode, preparation)
                    entry["model_state_after_request"] = worker.call("model_state")
                    entry["model_temperature"] = (
                        "cold_load_per_clip" if args.lifetime == "app" else "retained_session"
                    )
                    entry["repeat"] = repeat
                    entry["result_ready_script_elapsed_ms"] = (time.perf_counter() - STARTED) * 1000
                    records.append(entry)
                    # Save each completed request so an interrupted batch stays reviewable.
                    write_report(args.output, report)
                    print(
                        json.dumps(
                            {
                                "id": row["id"],
                                "mode": mode,
                                "wall_ms": round(wall, 1),
                                "phase": phase,
                            }
                        ),
                        flush=True,
                    )
        report["summary"] = summarize(records)
    finally:
        cleanup_errors = []
        if end_batch:
            start = time.perf_counter()
            try:
                report["release"] = worker.call("end_batch")
                report["release"]["wall_ms"] = (time.perf_counter() - start) * 1000
            except Exception as exc:  # noqa: BLE001 - continue shutdown without provider payloads
                cleanup_errors.append(type(exc).__name__)
        if client:
            client.close()
        if server:
            server.should_exit = True
            thread.join(30)
            report["server_shutdown_complete"] = not thread.is_alive()
            listener.close()
        try:
            worker.close()
        except Exception as exc:  # noqa: BLE001 - retain cleanup failure type only
            cleanup_errors.append(type(exc).__name__)
        report["worker_closed"] = worker._closed
        if cleanup_errors:
            report["cleanup_error_types"] = cleanup_errors
            raise RuntimeError("Benchmark cleanup failed")


def write_report(path, report):
    report["summary"] = summarize(report["records"])
    output_path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=OUTPUT / "dev-selection.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=["tiny", "whisper", "parakeet"], default="tiny")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--transport", choices=["pipeline", "http"], default="pipeline")
    parser.add_argument("--lifetime", choices=["app", "session"], default="app")
    parser.add_argument("--fusion", choices=["none", "auto"], default="auto")
    parser.add_argument("--beam", type=int, choices=[1, 5], default=5)
    parser.add_argument("--compute-type", choices=["float16", "int8_float16"], default="float16")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--smoke-count", type=int, default=0)
    parser.add_argument(
        "--context-modes",
        nargs="+",
        choices=["fresh", "cached", "provided"],
        default=["fresh", "cached"],
    )
    parser.add_argument("--max-seconds", type=int, default=600)
    parser.add_argument("--gpu-lock-timeout", type=int, default=30)
    args = parser.parse_args()
    if (
        args.device == "cuda"
        and args.engine == "parakeet"
        and args.lifetime == "app"
        and args.transport == "http"
        and (OUTPUT / "resident-extension-authorized.json").is_file()
    ):
        print("Lead reprioritized retained Pipeline diagnostics; skip further HTTP reload cohort.")
        return 78
    require_gpu_authorization(args.device)
    output_path(args.output)
    if args.output.exists():
        parser.error("Refuse overwriting an existing report")
    if args.device == "cpu" and args.engine != "tiny":
        parser.error("Heavy CPU duplication is outside this benchmark lane")
    if args.transport == "http" and "provided" in args.context_modes:
        parser.error("HTTP does not accept provided context")
    if args.repeats < 1 or args.max_seconds < 1 or args.smoke_count < 0:
        parser.error("Invalid batch bounds")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OPENROUTER_BUDGET_USD"] = "0"
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    worktree = Path(__file__).resolve().parents[1]
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=worktree, check=True, capture_output=True, text=True
    ).stdout.strip()
    report = {
        "schema_version": 1,
        "settings": vars(args)
        | {
            "selection": str(args.selection),
            "output": str(args.output),
            "tiny_settings": "tiny.en, beam1, int8, 16 hints" if args.engine == "tiny" else None,
        },
        "revision": revision,
        "selection_sha256": sha256(args.selection),
        "records": [],
        "status": "running",
        "paid_calls": 0,
        "microphone_calls": 0,
        "paste_calls": 0,
        "implementation_sha256": {
            str(path.relative_to(worktree)): sha256(path)
            for directory in ("src/contextvoice/app", "src/contextvoice/asr", "scripts")
            for path in (worktree / directory).glob("*.py")
            if directory != "scripts" or path.name.startswith("performance_")
        },
    }
    report["engine_settings"] = {
        "model": "tiny.en cached snapshot"
        if args.engine == "tiny"
        else "large-v3-turbo"
        if args.engine == "whisper"
        else "nemo-parakeet-tdt-0.6b-v3",
        "beam": 1 if args.engine == "tiny" else args.beam if args.engine == "whisper" else None,
        "compute_type": "int8"
        if args.engine == "tiny"
        else args.compute_type
        if args.engine == "whisper"
        else None,
        "max_context_terms": 16 if args.engine != "parakeet" else 0,
        "context_bias_supported": args.engine != "parakeet",
        "vad_filter": True if args.engine != "parakeet" else None,
        "temperature": 0.0 if args.engine != "parakeet" else None,
        "phonetic": "none",
        "asr_hints": False,
        "effective_context_hint_count": 0,
        "decoder": "none",
        "resolver": "none",
    }
    report["package_versions"] = {}
    for package in (
        "numpy",
        "faster-whisper",
        "ctranslate2",
        "onnx-asr",
        "onnxruntime-gpu",
        "torch",
        "soundfile",
        "fastapi",
        "uvicorn",
        "httpx",
    ):
        try:
            report["package_versions"][package] = version(package)
        except PackageNotFoundError:
            report["package_versions"][package] = None
    sampler = MemorySampler(args.device)
    sampler.sample()
    sampler.thread.start()
    exit_code = 0
    try:
        run(args, report)
        report["status"] = "completed"
    except Exception as exc:  # noqa: BLE001 - provider payloads may contain secrets
        # Provider errors can contain credentials. Retain type only.
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        exit_code = 1
    finally:
        report["memory"] = sampler.close()
        report["process_elapsed_ms"] = (time.perf_counter() - STARTED) * 1000
        write_report(args.output, report)
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
