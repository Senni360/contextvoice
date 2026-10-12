"""One authorized <=480s slot covering DEV and, only if frozen, diagnostic TEST."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from trie_turbo_protocol import RUN, read_json
from trie_turbo_run import AUTH, FROZEN, atomic_json, authorized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    grant = authorized()
    prior_path = RUN / "completion.json"
    prior = read_json(prior_path) if prior_path.exists() else None
    started = datetime.fromisoformat(prior["started_at"]) if prior else datetime.now(UTC)
    budget = min(
        480,
        grant.get("max_seconds", 480),
        (datetime.fromisoformat(grant["expires_at"]) - started).total_seconds(),
    )
    remaining_budget = budget - (datetime.now(UTC) - started).total_seconds()
    deadline = time.monotonic() + remaining_budget
    marker = {
        "started_at": started.isoformat(),
        "authorization": grant,
        "authorization_path": str(AUTH),
        "slot_budget_seconds": budget,
        "children": prior["children"] if prior else [],
        "paid_spend_usd": 0,
    }
    try:
        for stage in ("probe",) if args.probe else ("dev", "test"):
            if stage == "test":
                summary = RUN / "dev-summary.json"
                if (
                    not summary.exists()
                    or not read_json(summary)["complete"]
                    or not FROZEN.exists()
                ):
                    marker["test_skipped"] = "DEV grid incomplete; no selection or TEST claims"
                    break
            seconds = int(deadline - time.monotonic() - 25)
            if seconds < 40:
                marker[f"{stage}_skipped"] = (
                    "insufficient authorized time including cleanup reserve"
                )
                break
            command = [
                sys.executable,
                "-X",
                "faulthandler",
                str(Path(__file__).with_name("trie_turbo_run.py")),
                stage,
                "--max-seconds",
                str(seconds),
            ]
            if stage == "probe":
                command = [
                    sys.executable,
                    "-X",
                    "faulthandler",
                    str(Path(__file__).with_name("trie_turbo_probe.py")),
                ]
            log = RUN / f"{stage}-slot.log"
            child_start = datetime.now(UTC).isoformat()
            with log.open("a", encoding="utf-8") as handle:
                result = subprocess.run(
                    command, stdout=handle, stderr=subprocess.STDOUT, check=False
                )
            marker["children"].append(
                {
                    "stage": stage,
                    "exit_code": result.returncode,
                    "started_at": child_start,
                    "log": str(log),
                    "exited_at": datetime.now(UTC).isoformat(),
                }
            )
            if result.returncode != 0:
                marker["stopped"] = f"{stage} child exited {result.returncode}; evidence retained"
                break
    finally:
        # Child exit is confirmed; native unload is claimed only with explicit batch evidence.
        marker["child_processes_exited"] = True
        marker["ended_at"] = datetime.now(UTC).isoformat()
        marker["elapsed_seconds"] = (datetime.now(UTC) - started).total_seconds()
        marker["within_slot_budget"] = marker["elapsed_seconds"] <= budget
        batches = RUN / "batches.jsonl"
        if batches.exists():
            last = json.loads(batches.read_text(encoding="utf-8").splitlines()[-1])
            marker["native_unload_evidence"] = last
            marker["native_unload_confirmed"] = (
                last["post_cleanup_allocated_bytes"] == 0
                and last["post_cleanup_reserved_bytes"] == 0
            )
        else:
            marker["native_unload_confirmed"] = "no model-loaded batch artifact"
        if (RUN / "probe.json").exists():
            marker["probe_evidence"] = read_json(RUN / "probe.json")
        atomic_json(RUN / "completion.json", marker)
        print(json.dumps(marker, indent=2), flush=True)


if __name__ == "__main__":
    main()
