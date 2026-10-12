"""Wait read-only for the shared sync, then run the gated real CUDA smokes.

Run with the fallback interpreter while the shared interpreter is being built.
Never installs packages, restarts sync, downloads models or touches other workers.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"D:\contextvoice-data")
RUN = DATA / "runs" / "asr-gpu"
SHARED = DATA / "venv"


def readiness():
    command = (
        "Get-CimInstance Win32_Process -Filter \"Name = 'uv.exe'\" | "
        "Where-Object { $_.CommandLine -match '\\bsync\\b' } | "
        "Select-Object -ExpandProperty ProcessId"
    )
    processes = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", command],
        check=False,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if processes.returncode:
        raise RuntimeError("Could not inspect active uv sync processes")
    site = SHARED / "Lib" / "site-packages"
    state = {
        "status": "pending_environment",
        "checked_at": datetime.now(UTC).isoformat(),
        "uv_sync_pids": [int(line) for line in processes.stdout.splitlines() if line.strip()],
        "packages_present": {
            package: (site / package / "__init__.py").is_file()
            for package in ["torch", "onnxruntime", "onnx_asr", "faster_whisper"]
        },
        "sync_logs": {},
    }
    for name in ["uv-sync.log", "uv-sync2.log"]:
        path = DATA / "runs" / name
        if path.is_file():
            state["sync_logs"][name] = {
                "modified_at": datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(),
                "tail": path.read_text(encoding="utf-8", errors="replace").splitlines()[-8:],
            }
    state["ready"] = not state["uv_sync_pids"] and all(state["packages_present"].values())
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=float, default=1200)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be nonnegative")
    RUN.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.wait_seconds
    while True:
        state = readiness()
        (RUN / "gpu-readiness.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
        if state["ready"]:
            break
        if time.monotonic() >= deadline:
            print(
                "Shared environment still pending; no GPU completion marker published", flush=True
            )
            raise SystemExit(2)
        time.sleep(min(20, max(0, deadline - time.monotonic())))
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        UV_CACHE_DIR=str(DATA / "venv-cache"),
        UV_LINK_MODE="copy",
    )
    command = [
        str(SHARED / "Scripts" / "python.exe"),
        str(ROOT / "scripts" / "asr_smoke.py"),
        "--device",
        "cuda",
        "--clip-seconds",
        "5",
        "--output",
        str(RUN / "gpu-smoke-retry.json"),
        "--gpu-complete",
        str(RUN / "gpu-complete.json"),
    ]
    print("Shared sync finished; starting real CUDA smoke", flush=True)
    with (RUN / "gpu-smoke-retry.log").open("w", encoding="utf-8") as output:
        result = subprocess.run(
            command, check=False, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT
        )
    print(f"CUDA smoke exited {result.returncode}; see gpu-smoke-retry.log", flush=True)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
