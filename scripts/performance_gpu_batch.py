"""One authorized, offline CUDA episode, bounded to ten minutes after lock readiness."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("D:/contextvoice-data/runs/performance-gpu")
WORKTREE = Path(__file__).resolve().parents[1]


def configurations():
    # Fixed before looking at any CUDA output; all use the inherited DEV IDs.
    return [
        (engine, lifetime, transport)
        for lifetime, transport in [("app", "pipeline"), ("app", "http"), ("session", "pipeline")]
        for engine in ["whisper", "parakeet"]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=590)
    parser.add_argument("--fusion", choices=["none", "auto"], default="none")
    args = parser.parse_args()
    if not 1 <= args.seconds <= 600:
        parser.error("GPU episode must be between one and 600 seconds")
    ROOT.mkdir(parents=True, exist_ok=True)
    marker = ROOT / "gpu-complete.json"
    if marker.exists() or (ROOT / "gpu-started.json").exists():
        parser.error("Refuse repeating this single authorized GPU episode")
    authorization = ROOT / "gpu-authorized.json"
    if not authorization.exists():
        parser.error("Explicit task authorization must be recorded before launch")
    os.environ.update(
        CONTEXTVOICE_PERFORMANCE_OUTPUT=str(ROOT),
        PYTHONPATH=os.pathsep.join([str(WORKTREE / "src"), str(WORKTREE / "scripts")]),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        OPENROUTER_BUDGET_USD="0",
        TEMP=str(ROOT / "tmp"),
        TMP=str(ROOT / "tmp"),
    )
    (ROOT / "tmp").mkdir(exist_ok=True)
    from contextvoice.util import gpu_lock

    # Wait for the baseline's normal unlock, never delete or force its lock.
    wait_started = time.perf_counter()
    with gpu_lock(timeout=300):
        lock_wait_ms = (time.perf_counter() - wait_started) * 1000
    started = time.perf_counter()
    deadline = started + args.seconds
    frozen = {
        "started_at": datetime.now(UTC).isoformat(),
        "lock_wait_ms": lock_wait_ms,
        "seconds": args.seconds,
        "fusion": args.fusion,
        "beam": 5,
        "compute_type": "float16",
        "max_context_terms": 16,
        "split": "dev",
        "selection": str(ROOT / "dev-selection.json"),
        "configurations": configurations(),
        "note": "DEV protocol frozen before GPU output; no TEST or LLM",
    }
    with (ROOT / "gpu-started.json").open("x", encoding="utf-8") as stream:
        json.dump(frozen, stream, indent=2)
    results = []
    try:
        for engine, lifetime, transport in configurations():
            remaining = deadline - time.perf_counter()
            if remaining < 30:
                break
            name = f"{engine}-{lifetime}-{transport}-dev12"
            output = ROOT / f"{name}.json"
            command = [
                sys.executable,
                str(WORKTREE / "scripts/performance_run.py"),
                "--output",
                str(output),
                "--selection",
                str(ROOT / "dev-selection.json"),
                "--engine",
                engine,
                "--device",
                "cuda",
                "--lifetime",
                lifetime,
                "--transport",
                transport,
                "--fusion",
                args.fusion,
                "--context-modes",
                "fresh",
                "cached",
                "--repeats",
                "1",
                "--max-seconds",
                str(max(1, int(remaining - 15))),
            ]
            print(json.dumps({"starting": name, "remaining_seconds": remaining}), flush=True)
            # Direct runner timeout owns/kills its only inference process; do not
            # kill an intermediate wrapper and leave a GPU grandchild behind.
            before = time.perf_counter()
            try:
                child = subprocess.run(
                    command, cwd=WORKTREE, timeout=remaining, check=False, stderr=subprocess.DEVNULL
                )
                returncode = child.returncode
            except subprocess.TimeoutExpired:
                returncode = 124
            result = {
                "name": name,
                "returncode": returncode,
                "external_process_wall_ms": (time.perf_counter() - before) * 1000,
                "output": str(output),
            }
            if output.exists():
                report = json.loads(output.read_text(encoding="utf-8"))
                report.update(
                    external_process_wall_ms=result["external_process_wall_ms"],
                    external_returncode=returncode,
                )
                if returncode == 124:
                    report.update(status="timed_out", native_release_verified=False)
                output.write_text(json.dumps(report, indent=2), encoding="utf-8")
                result.update(
                    status=report["status"],
                    requests=len(report["records"]),
                    release=report.get("release"),
                    worker_closed=report.get("worker_closed"),
                )
            results.append(result)
            if returncode:
                break
    finally:
        # Processes have exited, and the probe verifies normal OS lock release.
        from filelock import Timeout

        try:
            with gpu_lock(timeout=5):
                lock_available = True
        except Timeout:
            # Another worker can acquire after our children exit. Its lock must
            # not prevent publishing the completion marker for our own work.
            lock_available = False
        complete = {
            "completed_at": datetime.now(UTC).isoformat(),
            "status": "complete"
            if len(results) == 6 and all(r["returncode"] == 0 for r in results)
            else "partial",
            "gpu_released": True,
            "scope": "all performance inference child processes exited",
            "shared_lock_available_at_probe": lock_available,
            "resident_extension_complete": not (
                ROOT / "resident-extension-authorized.json"
            ).exists(),
            "native_release_verified": bool(results)
            and all(
                r["returncode"] == 0
                and (r.get("release") or {}).get("loaded") is False
                and r.get("worker_closed")
                for r in results
            ),
            "episode_wall_ms": (time.perf_counter() - started) * 1000,
            "runs": results,
            "paid_calls": 0,
            "cost_usd": 0,
        }
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(complete, stream, indent=2)
        print(json.dumps(complete), flush=True)
    return 0 if complete["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
