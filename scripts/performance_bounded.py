"""Apply an external wall-clock bound to one performance_run.py batch."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from performance_protocol import OUTPUT, output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=660)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    runner_args = args.runner_args
    if runner_args[:1] == ["--"]:
        runner_args = runner_args[1:]
    if args.timeout < 1 or not runner_args:
        parser.error("Require positive timeout and runner arguments after --")
    if "--output" not in runner_args or runner_args.index("--output") + 1 >= len(runner_args):
        parser.error("Provide --output followed by a new report path")
    report_path = output_path(runner_args[runner_args.index("--output") + 1])
    if report_path.exists():
        parser.error("Refuse replacing or modifying an existing report")
    worktree = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    temporary = output_path(OUTPUT / "tmp" / "placeholder").parent
    environment.update(
        {
            "PYTHONPATH": os.pathsep.join([str(worktree / "src"), str(worktree / "scripts")]),
            "PYTHONDONTWRITEBYTECODE": "1",
            "TEMP": str(temporary),
            "TMP": str(temporary),
            "HF_HUB_OFFLINE": "1",
            "OPENROUTER_BUDGET_USD": "0",
            "UV_CACHE_DIR": "D:/contextvoice-data/uv-cache",
        }
    )
    started = time.perf_counter()
    try:
        child = subprocess.run(
            [sys.executable, str(worktree / "scripts/performance_run.py"), *runner_args],
            cwd=worktree,
            env=environment,
            check=False,
            timeout=args.timeout,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report.update(
                {
                    "status": "timed_out",
                    "native_release_verified": False,
                    "external_process_wall_ms": (time.perf_counter() - started) * 1000,
                }
            )
            report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Batch terminated at external deadline; native release verification is pending.")
        return 124
    external_ms = (time.perf_counter() - started) * 1000
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["external_process_wall_ms"] = external_ms
        report["external_returncode"] = child.returncode
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"External process wall: {external_ms:.1f} ms")
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
