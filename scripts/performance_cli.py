"""Actual fresh-process CLI CPU smoke on a prefix of the frozen DEV selection."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from performance_protocol import OUTPUT, load_selection, output_path, sha256, summarize
from performance_run import ROOT, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=OUTPUT / "dev-selection.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=2)
    args = parser.parse_args()
    destination = output_path(args.output)
    if destination.exists():
        parser.error("Refuse overwriting results")
    clips = load_selection(args.selection)["clips"][: args.count]
    if not 1 <= args.count <= len(clips):
        parser.error("Invalid selection prefix length")
    worktree = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": os.pathsep.join([str(worktree / "src"), str(worktree / "scripts")]),
            "CUDA_VISIBLE_DEVICES": "",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OPENROUTER_BUDGET_USD": "0",
        }
    )
    report = {
        "transport": "actual CLI subprocess",
        "engine": "tiny.en CPU beam1 int8 16 hints",
        "selection_sha256": sha256(args.selection),
        "records": [],
        "status": "running",
        "child_memory": "pending; parent RSS does not measure CLI subprocess memory",
        "paid_calls": 0,
    }
    for row in clips:
        start = time.perf_counter()
        child = subprocess.run(
            [
                sys.executable,
                "-m",
                "contextvoice.cli",
                "transcribe",
                row["audio_path"],
                "--device",
                "cpu",
                "--asr",
                "performance_run:TinyWhisper",
                "--repo",
                str(ROOT / "repos" / row["context_id"].removeprefix("repo-")),
                "--output",
                "json",
                "--refresh-context",
            ],
            cwd=worktree,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=90,
            check=False,
        )
        wall = (time.perf_counter() - start) * 1000
        if child.returncode:
            report["status"] = "failed"
            report["returncode"] = child.returncode
            break
        payload = json.loads(child.stdout)
        report["records"].append(record(row, payload, wall, "cold_process", "fresh"))
        report["summary"] = summarize(report["records"])
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"id": row["id"], "cold_process_ms": round(wall, 1)}), flush=True)
    else:
        report["status"] = "completed"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
