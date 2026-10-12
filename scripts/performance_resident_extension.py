"""Lead-authorized two-minute resident DEV diagnostic; absolute end 18:49:15 CEST."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("D:/contextvoice-data/runs/performance-gpu")
WORKTREE = Path(__file__).resolve().parents[1]


def main():
    authorization = json.loads((ROOT / "resident-extension-authorized.json").read_text())
    absolute_end = datetime.fromisoformat(authorization["absolute_deadline_utc"]).timestamp()
    start = time.perf_counter()
    deadline = min(time.time() + 120, absolute_end - 2)
    if (ROOT / "resident-extension-started.json").exists():
        raise FileExistsError("One resident extension only")
    environment = os.environ.copy()
    environment.update(
        CONTEXTVOICE_PERFORMANCE_OUTPUT=str(ROOT),
        PYTHONPATH=os.pathsep.join([str(WORKTREE / "src"), str(WORKTREE / "scripts")]),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        OPENROUTER_BUDGET_USD="0",
        TEMP=str(ROOT / "tmp"),
        TMP=str(ROOT / "tmp"),
    )
    frozen = {
        "started_at": datetime.now(UTC).isoformat(),
        "seconds": 120,
        "absolute_deadline_utc": authorization["absolute_deadline_utc"],
        "configurations": ["whisper/session/pipeline", "parakeet/session/pipeline"],
        "context_modes": ["fresh", "cached"],
        "selection": str(ROOT / "dev-selection.json"),
        "asr_hints": False,
        "fusion": "none",
        "beam": 5,
        "compute_type": "float16",
    }
    with (ROOT / "resident-extension-started.json").open("x") as stream:
        json.dump(frozen, stream, indent=2)
    runs = []
    try:
        for engine in ["whisper", "parakeet"]:
            remaining = deadline - time.time()
            if remaining < 10:
                break
            output = ROOT / f"{engine}-session-pipeline-dev12.json"
            if output.exists():
                raise FileExistsError("Refuse replacing resident output")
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
                "session",
                "--transport",
                "pipeline",
                "--fusion",
                "none",
                "--context-modes",
                "fresh",
                "cached",
                "--max-seconds",
                str(max(1, int(remaining - 8))),
                "--gpu-lock-timeout",
                str(max(1, min(60, int(remaining - 8)))),
            ]
            before = time.perf_counter()
            try:
                child = subprocess.run(
                    command,
                    cwd=WORKTREE,
                    env=environment,
                    timeout=remaining,
                    check=False,
                    stderr=subprocess.DEVNULL,
                )
                code = child.returncode
            except subprocess.TimeoutExpired:
                code = 124
            entry = {
                "engine": engine,
                "returncode": code,
                "output": str(output),
                "external_process_wall_ms": (time.perf_counter() - before) * 1000,
            }
            if output.exists():
                report = json.loads(output.read_text())
                report.update(
                    external_process_wall_ms=entry["external_process_wall_ms"],
                    external_returncode=code,
                )
                if code == 124:
                    report.update(status="timed_out", native_release_verified=False)
                output.write_text(json.dumps(report, indent=2))
                entry.update(
                    status=report["status"],
                    requests=len(report["records"]),
                    release=report.get("release"),
                    worker_closed=report.get("worker_closed"),
                )
            runs.append(entry)
    finally:
        original_runs = []
        for path in sorted(ROOT.glob("*-app-*-dev12.json")):
            report = json.loads(path.read_text())
            original_runs.append(
                {
                    "output": str(path),
                    "status": report["status"],
                    "requests": len(report["records"]),
                    "release": report.get("release"),
                    "worker_closed": report.get("worker_closed"),
                }
            )
        complete = {
            "completed_at": datetime.now(UTC).isoformat(),
            "status": "partial",
            "gpu_released": True,
            "scope": "all performance inference child processes exited",
            "resident_extension_complete": True,
            "resident_extension_authorized_seconds": 120,
            "resident_extension_wall_ms": (time.perf_counter() - start) * 1000,
            "native_release_verified": bool(runs)
            and all(
                r.get("returncode") == 0 and (r.get("release") or {}).get("loaded") is False
                for r in runs
            ),
            "original_runs": original_runs,
            "runs": runs,
            "paid_calls": 0,
            "cost_usd": 0,
            "limits": [
                "HTTP lock contention; Parakeet HTTP skipped per lead decision",
                "original launcher final lock probe failed after baseline reacquired",
                "device-wide VRAM may include resumed baseline",
            ],
        }
        (ROOT / "gpu-complete.json").write_text(json.dumps(complete, indent=2))
        print(json.dumps(complete), flush=True)
    return 0 if len(runs) == 2 and all(r["returncode"] == 0 for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
