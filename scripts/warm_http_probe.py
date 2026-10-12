"""Bounded real-loopback product residency probe; models remain offline and opt-in.

Prepare validates the frozen DEV inputs without importing acoustic backends.
Run requires a dated, scoped authorization JSON for every CUDA episode.
All results, supervisor stop files, and child output belong on the data drive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from copy import copy
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("D:/contextvoice-data")
RUN = DATA / "runs/warm-http"
SELECTION = DATA / "runs/performance-gpu/dev-selection.json"
AUTH = RUN / "gpu-authorized.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def package_versions():
    result = {}
    for package in (
        "numpy",
        "torch",
        "faster-whisper",
        "ctranslate2",
        "onnx-asr",
        "onnxruntime-gpu",
        "onnxruntime",
        "soundfile",
        "fastapi",
        "uvicorn",
        "httpx",
    ):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def compare_plain_diagnostic(records, engine):
    path = DATA / "runs/performance-gpu" / f"{engine}-session-pipeline-dev12.json"
    if not path.is_file():
        return {"status": "missing_prior_diagnostic"}
    prior = json.loads(path.read_text(encoding="utf-8"))
    index = {(row["id"], row["context_mode"]): row for row in prior["records"]}
    matched = []
    for row in records:
        old = index.get((row["id"], row["context_mode"]))
        if row["status"] != 200 or old is None:
            continue
        payload = row["result"]
        matched.append(
            {
                "id": row["id"],
                "context_mode": row["context_mode"],
                "same_context": row["context_sha256"] == old["context_sha256"],
                "same_base_text": payload["rich"]["base"]["text"] == old["text"],
                "same_final_text": payload["text"] == old["text"],
            }
        )
    return {
        "scope": "earlier plain session pipeline; not a cold guarded HTTP control",
        "source": str(path),
        "source_sha256": digest(path),
        "matched": len(matched),
        "expected": 24,
        "same_context": sum(row["same_context"] for row in matched),
        "same_base_text": sum(row["same_base_text"] for row in matched),
        "same_final_text": sum(row["same_final_text"] for row in matched),
        "rows": matched,
    }


def load_selection(path=SELECTION):
    selection = json.loads(Path(path).read_text(encoding="utf-8"))
    manifest = Path(selection["manifest"])
    if digest(manifest) != selection["manifest_sha256"]:
        raise ValueError("Frozen manifest hash differs")
    rows = selection["clips"]
    if len(rows) != 12 or len({row["id"] for row in rows}) != 12:
        raise ValueError("Expected exactly 12 unique frozen DEV clips")
    manifest_rows = {
        row["id"]: row
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and (row := json.loads(line))
    }
    for row in rows:
        if row["split"] != "dev":
            raise ValueError("Only frozen DEV is allowed")
        if digest(row["audio_path"]) != row["audio_sha256"]:
            raise ValueError("Frozen audio hash differs")
        for field in ("audio", "text", "target_terms", "context_id", "speaker", "split"):
            if row[field] != manifest_rows[row["id"]][field]:
                raise ValueError("Frozen row differs from manifest")
        repo = DATA / "repos" / row["context_id"].removeprefix("repo-")
        if not repo.is_dir():
            raise ValueError("Frozen input repository is missing")
    return rows


def authorize(engine, warm, seconds, path=AUTH, now=None):
    """Presence alone is insufficient: explicit scope and live slot are required."""
    grant = json.loads(Path(path).read_text(encoding="utf-8"))
    now = now or datetime.now(UTC)
    start = datetime.fromisoformat(grant["not_before"])
    end = datetime.fromisoformat(grant["expires_at"])
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("GPU slot requires timezone-aware timestamps")
    if (
        grant.get("authorized") is not True
        or grant.get("worker") != "warm-http"
        or engine not in grant.get("engines", [])
        or ("warm" if warm else "cold") not in grant.get("lifetimes", [])
        or not start <= now < end
        or seconds > min(180, grant.get("max_seconds", 0), (end - now).total_seconds())
    ):
        raise ValueError("GPU authorization does not grant this bounded episode")
    return {"sha256": digest(path), "expires_at": grant["expires_at"]}


def summarize(records):
    import numpy as np

    summary = {}
    for mode in ("fresh", "cached"):
        rows = [row for row in records if row["context_mode"] == mode and row["status"] == 200]
        if not rows:
            summary[mode] = {"successful": 0, "expected": 12, "complete": False}
            continue
        metrics = [row["metrics"] for row in rows]
        hits = sum(metric["target_hits"] for metric in metrics)
        targets = sum(metric["target_count"] for metric in metrics)
        errors = sum(metric["word_errors"] for metric in metrics)
        words = sum(metric["reference_words"] for metric in metrics)
        value = {
            "successful": len(rows),
            "expected": 12,
            "complete": len(rows) == 12,
            "target_hits": hits,
            "target_count": targets,
            "term_acc": hits / targets,
            "term_fa_per_utterance": sum(m["term_fa"] for m in metrics) / len(rows),
            "word_errors": errors,
            "reference_words": words,
            "wer": errors / max(1, words),
            "first_model_use_ms": next(
                (row["wall_ms"] for row in rows if row["first_model_use"]), None
            ),
        }
        # Include first use in the all-request distribution, expose steady clips separately.
        for label, subset in (
            ("all_http", rows),
            ("steady_http", [row for row in rows if not row["first_model_use"]]),
        ):
            times = [row["wall_ms"] for row in subset]
            value[label] = {
                "n": len(times),
                "p50_ms": float(np.percentile(times, 50)) if times else None,
                "p95_ms": float(np.percentile(times, 95)) if times else None,
                "under_1500": sum(t < 1500 for t in times),
            }
        accounted = [row["wall_ms"] + row["precollect_ms"] for row in rows]
        value["http_plus_precollection"] = {
            "p50_ms": float(np.percentile(accounted, 50)),
            "p95_ms": float(np.percentile(accounted, 95)),
        }
        summary[mode] = value
    return summary


class MockASR:
    """CPU-only native lifetime stand-in for the loopback transport tests."""

    effective_device = "cpu"
    supports_context = False

    def __init__(self, device="cpu"):
        if device != "cpu":
            raise ValueError("MockASR is CPU-only")
        self.loaded = False
        self.loads = self.calls = self.exits = 0
        self.started = threading.Event()
        self.finish = None

    @contextmanager
    def session(self):
        self.loaded = True
        self.loads += 1
        try:
            yield self
        finally:
            self.loaded = False
            self.exits += 1

    def transcribe(self, audio, ctx=None):
        from contextvoice.types import Transcript

        assert ctx is None
        self.calls += 1
        self.started.set()
        if self.finish is not None and not self.finish.wait(10):
            raise RuntimeError("Mock inference exceeded bound")
        return Transcript("offline", engine="mock")

    def close(self):
        self.loaded = False


@contextmanager
def loopback(api):
    """Bind before launch so HTTP always targets the actual chosen ephemeral port."""
    import uvicorn

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(
            api,
            host="127.0.0.1",
            port=port,
            log_level="critical",
            access_log=False,
            timeout_graceful_shutdown=20,
        )
    )
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError("Loopback startup failed")
            time.sleep(0.01)
        yield f"http://127.0.0.1:{port}", server
    finally:
        server.should_exit = True
        thread.join(25)
        listener.close()
        if thread.is_alive():
            raise RuntimeError("Server did not drain within shutdown bound")


def child(args):
    import httpx

    from contextvoice.app.pipeline import PipelineOptions
    from contextvoice.app.server import create_app
    from contextvoice.eval.metrics import score_text

    grant = authorize(args.engine, args.warm, args.max_seconds)
    rows = load_selection(args.selection)
    wavs = {row["id"]: Path(row["audio_path"]).read_bytes() for row in rows}
    options = PipelineOptions(
        asr=args.engine,
        device="cuda",
        fusion="auto",
        fusion_mode="conservative",
        asr_hints=False,
        keep_model_loaded=args.warm,
    )
    api = create_app(options=options)
    report = {
        "schema_version": 1,
        "engine": args.engine,
        "warm": args.warm,
        "authorization": grant,
        "selection_sha256": digest(args.selection),
        "options": options.__dict__,
        "package_versions": package_versions(),
        "status": "running",
        "records": [],
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "implementation_sha256": {
            str(p.relative_to(ROOT)): digest(p)
            for p in (ROOT / "src/contextvoice/app").glob("*.py")
        },
        "paid_calls": 0,
        "microphone_calls": 0,
        "paste_calls": 0,
        "probe_sha256": digest(__file__),
    }
    started = time.monotonic()
    stop_at = started + args.max_seconds - 30
    stop = threading.Event()
    engine_instance = None
    first_success = False
    write_json(args.output, report)
    try:
        with loopback(api) as (url, server):

            def watchdog():
                while not stop.wait(0.1):
                    if args.stop_file.exists() or time.monotonic() >= stop_at:
                        server.should_exit = True
                        return

            watcher = threading.Thread(target=watchdog)
            watcher.start()
            try:
                # Model first-load can exceed 35s. The episode watchdog still
                # bounds the request and reserves time for native drain/exit.
                with httpx.Client(
                    timeout=httpx.Timeout(args.max_seconds - 30, connect=5), trust_env=False
                ) as client:
                    report["initial_health"] = client.get(url + "/health").json()
                    invalid = []
                    for body, content_type in (
                        (b"", "audio/wav"),
                        (b"bad", "audio/wav"),
                        (b"bad", "text/plain"),
                    ):
                        response = client.post(
                            url + "/transcribe",
                            content=body,
                            headers={"Content-Type": content_type},
                        )
                        invalid.append(response.status_code)
                    report["invalid_statuses"] = invalid
                    report["after_invalid_health"] = client.get(url + "/health").json()
                    report["invalid_no_asr_instance"] = api.state.pipeline.asr.instance is None
                    for mode in ("cached", "fresh"):
                        for row in rows:
                            if args.stop_file.exists() or time.monotonic() >= stop_at:
                                report["status"] = "bounded_partial"
                                break
                            repo = DATA / "repos" / row["context_id"].removeprefix("repo-")
                            params = {"repo": str(repo), "refresh_context": mode == "fresh"}
                            entry = {
                                "id": row["id"],
                                "context_mode": mode,
                                "first_model_use": not first_success,
                                "precollect_ms": 0,
                                "audio_sha256": row["audio_sha256"],
                            }
                            if mode == "cached":
                                report["in_flight"] = {
                                    "id": row["id"],
                                    "context_mode": mode,
                                    "route": "/context/refresh",
                                }
                                write_json(args.output, report)
                                t0 = time.perf_counter()
                                response = client.post(
                                    url + "/context/refresh", params={"repo": str(repo)}
                                )
                                entry["precollect_ms"] = (time.perf_counter() - t0) * 1000
                                entry["precollect_status"] = response.status_code
                                if response.status_code != 200:
                                    entry.update(
                                        status=response.status_code, failure="precollection"
                                    )
                                    report["records"].append(entry)
                                    report["in_flight"] = None
                                    write_json(args.output, report)
                                    continue
                            report["in_flight"] = {
                                "id": row["id"],
                                "context_mode": mode,
                                "route": "/transcribe",
                            }
                            write_json(args.output, report)
                            t0 = time.perf_counter()
                            response = client.post(
                                url + "/transcribe",
                                params=params,
                                content=wavs[row["id"]],
                                headers={"Content-Type": "audio/wav"},
                            )
                            entry.update(
                                status=response.status_code,
                                wall_ms=(time.perf_counter() - t0) * 1000,
                            )
                            if response.status_code == 200:
                                first_success = True
                                payload = response.json()
                                entry["result"] = payload
                                entry["context_sha256"] = hashlib.sha256(
                                    json.dumps(
                                        payload["context"], sort_keys=True, ensure_ascii=False
                                    ).encode()
                                ).hexdigest()
                                entry["metrics"] = score_text(
                                    row["text"],
                                    payload["text"],
                                    row["target_terms"],
                                    [term["text"] for term in payload["context"]["terms"]],
                                ).to_dict()
                                entry["base_metrics"] = score_text(
                                    row["text"],
                                    payload["rich"]["base"]["text"],
                                    row["target_terms"],
                                    [term["text"] for term in payload["context"]["terms"]],
                                ).to_dict()
                            else:
                                entry["failure"] = "http_transcription"
                            report["records"].append(entry)
                            report["in_flight"] = None
                            report["last_health"] = client.get(url + "/health").json()
                            engine_instance = api.state.pipeline.asr.instance
                            write_json(args.output, report)
                    if report["status"] == "running":
                        report["status"] = (
                            "completed"
                            if len(report["records"]) == 24
                            and all(row["status"] == 200 for row in report["records"])
                            else "failed_requests"
                        )
            finally:
                # Capture even a timed-out first request's engine before owned
                # lifespan cleanup clears the adapter. Never access its backend.
                engine_instance = api.state.pipeline.asr.instance
                stop.set()
                watcher.join(2)
    except Exception as error:  # noqa: BLE001 - record safe type, never provider payloads
        # Provider payloads can contain secrets; record type only, never arbitrary str(error).
        report.update(status="failed", failure_type=type(error).__name__)
        report["failed_request"] = report.get("in_flight")
    finally:
        report["shutdown"] = {
            "residency": api.state.worker.residency,
            "worker_closed": api.state.worker._closed,
            "native_loaded": engine_instance.loaded if engine_instance is not None else None,
            "adapter_instance_cleared": api.state.pipeline.asr.instance is None,
        }
        report["summary"] = summarize(report["records"])
        report["plain_diagnostic_comparison"] = compare_plain_diagnostic(
            report["records"], args.engine
        )
        report["episode_wall_ms"] = (time.monotonic() - started) * 1000
        write_json(args.output, report)
    return int(report["status"] != "completed")


def supervise(args):
    authorize(args.engine, args.warm, args.max_seconds)
    load_selection(args.selection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stop_file = args.output.with_suffix(".stop")
    stop_file.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        TEMP=str(RUN / "tmp"),
        TMP=str(RUN / "tmp"),
    )
    Path(env["TEMP"]).mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "child",
        "--engine",
        args.engine,
        "--warm" if args.warm else "--no-warm",
        "--output",
        str(args.output),
        "--selection",
        str(args.selection),
        "--max-seconds",
        str(args.max_seconds),
        "--stop-file",
        str(stop_file),
    ]
    t0 = time.monotonic()
    forced = False
    with args.output.with_suffix(".log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            while process.poll() is None:
                elapsed = time.monotonic() - t0
                if elapsed >= args.max_seconds - 25:
                    stop_file.touch()
                if elapsed >= args.max_seconds:
                    forced = True
                    process.kill()
                    break
                time.sleep(0.2)
        finally:
            if process.poll() is None:
                stop_file.touch()
                try:
                    process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    forced = True
                    process.kill()
            returncode = process.wait(timeout=10)
    from filelock import Timeout

    from contextvoice.util import gpu_lock

    available = False
    try:
        with gpu_lock(timeout=0):
            available = True
    except Timeout:
        pass
    external = {
        "pid": process.pid,
        "returncode": returncode,
        "process_exited": process.poll() is not None,
        "forced_termination": forced,
        "gpu_lock_acquirable_after_exit": available,
        "wall_ms": (time.monotonic() - t0) * 1000,
    }
    write_json(args.output.with_suffix(".supervisor.json"), external)
    print(json.dumps(external))
    return int(returncode != 0 or forced or not available)


def batch(args):
    """Two sequential product engines within one shared wall-clock episode."""
    for engine in ("whisper", "parakeet"):
        authorize(engine, args.warm, args.max_seconds)
    load_selection(args.selection)
    started = time.monotonic()
    episode = {
        "started_at": datetime.now(UTC).isoformat(),
        "max_seconds": args.max_seconds,
        "engines": ["whisper", "parakeet"],
        "warm": args.warm,
        "runs": [],
    }
    write_json(RUN / "gpu-started.json", episode)
    try:
        for index, engine in enumerate(episode["engines"]):
            remaining = int(args.max_seconds - (time.monotonic() - started) - 1)
            if remaining < 45:
                episode["runs"].append({"engine": engine, "status": "no_remaining_slot"})
                break
            child_args = copy(args)
            child_args.engine = engine
            child_args.max_seconds = min(90, remaining) if index == 0 else remaining
            child_args.output = RUN / f"{engine}-{'warm' if args.warm else 'cold'}.json"
            code = supervise(child_args)
            external = json.loads(child_args.output.with_suffix(".supervisor.json").read_text())
            episode["runs"].append(
                {
                    "engine": engine,
                    "returncode": code,
                    "output": str(child_args.output),
                    "supervisor": external,
                }
            )
            if not external["process_exited"] or not external["gpu_lock_acquirable_after_exit"]:
                break
    finally:
        episode["completed_at"] = datetime.now(UTC).isoformat()
        episode["wall_ms"] = (time.monotonic() - started) * 1000
        episode["status"] = (
            "complete"
            if len(episode["runs"]) == 2
            and all(row.get("returncode") == 0 for row in episode["runs"])
            else "partial"
        )
        write_json(RUN / "gpu-complete.json", episode)
    print(json.dumps(episode))
    return int(episode["status"] != "complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "batch", "child"))
    parser.add_argument("--engine", choices=("whisper", "parakeet"), default="whisper")
    parser.add_argument("--warm", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--output", type=Path, default=RUN / "whisper-warm.json")
    parser.add_argument("--max-seconds", type=int, default=180)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args()
    if not 45 <= args.max_seconds <= 180:
        parser.error("episode must be bounded to 45..180 seconds")
    if not args.output.resolve().is_relative_to(DATA.resolve()):
        parser.error("results must be on the data drive")
    if args.command == "prepare":
        rows = load_selection(args.selection)
        prepared = {
            "clips": len(rows),
            "voices": len({r["speaker"] for r in rows}),
            "selection_sha256": digest(args.selection),
            "gpu_executed": False,
            "required_authorization": str(AUTH),
        }
        write_json(RUN / "prepared.json", prepared)
        print(json.dumps(prepared))
        return 0
    if args.command == "child":
        if args.stop_file is None:
            parser.error("child requires supervisor stop-file")
        return child(args)
    if args.command == "batch":
        return batch(args)
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
