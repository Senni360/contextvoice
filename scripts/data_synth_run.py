"""Wait for the shared sync, run offline tests, then deliver pilot and full dataset."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    worktree = Path(__file__).resolve().parents[1]
    root = Path("D:/contextvoice-data")
    run = root / "runs/data-synth"
    run.mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONPATH"] = str(worktree / "src")
    start = time.monotonic()
    while True:
        probe = subprocess.run([sys.executable, "-c",
                                "import numpy, scipy, soundfile, kokoro_onnx, pytest, dotenv, httpx, filelock"],
                               capture_output=True, check=False)
        if probe.returncode == 0:
            break
        elapsed = time.monotonic() - start
        (run / "progress.md").write_text(
            f"# data-synth progress\n\nShared sync pending ({elapsed:.0f}s waited).\n"
            "10 shallow clones and Kokoro assets ready on D:.\n"
            "Builder committed; 7 stdlib contract assertions passed.\n"
            "Next: offline tests, 30-clip pilot, 600-clip full set.\n", encoding="utf-8")
        if elapsed > 3600:
            raise RuntimeError("Shared dependencies unavailable after one hour; adapter is committed")
        time.sleep(15)
    reports = []
    for phase, arguments in [
        ("tests", ["-m", "pytest", "tests/data_synth", "-q"]),
        ("pilot", ["scripts/data_synth_build.py", "pilot"]),
        ("pilot-audit", ["scripts/data_synth_audit.py", str(root / "datasets/synth-coding-pilot")]),
        ("full", ["scripts/data_synth_build.py", "build"]),
        ("full-audit", ["scripts/data_synth_audit.py", str(root / "datasets/synth-coding")]),
    ]:
        before = time.monotonic()
        with (run / f"{phase}.log").open("w", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, *arguments], cwd=worktree,
                                     stdout=log, stderr=subprocess.STDOUT, check=False)
        reports.append({"phase": phase, "exit_code": process.returncode,
                        "wall_s": round(time.monotonic() - before, 3)})
        (run / "timings.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
        print(json.dumps(reports[-1]), flush=True)
        if process.returncode:
            raise RuntimeError(f"{phase} failed; see {run / (phase + '.log')}")


if __name__ == "__main__":
    main()
