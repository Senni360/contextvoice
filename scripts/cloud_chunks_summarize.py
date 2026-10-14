"""Recompute aggregate paced replay timings offline; never print private text."""

from __future__ import annotations

import argparse
import json

import numpy as np
from cloud_chunks_replay import private_path, read_rows, summarize, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    records = [row for source in args.records for row in read_rows(private_path(source))]
    calls = [call for row in records for call in row.get("calls", []) if call["status"] == "ok"]
    result = {
        "all": summarize(records),
        "by_split": {s: summarize([r for r in records if r["split"] == s]) for s in ("dev", "test")},
        "by_split_language": {
            s: {g: summarize([r for r in records if r["split"] == s and r["language_group"] == g])
                for g in ("en", "nl_mixed", "unknown")} for s in ("dev", "test")},
        "request_stages": {
            key: {"n": len(calls), "p50": float(np.percentile([c[key] for c in calls], 50)),
                  "p95": float(np.percentile([c[key] for c in calls], 95)),
                  "max": max(c[key] for c in calls)}
            for key in ("request_latency_ms", "encoding_ms", "client_wall_ms", "audio_seconds", "size_policy_bound")
        } if calls else {},
        "gold_review": {"accuracy": "not measured", "genuine_wrong_changes": "not measured"},
        "composer_editable": "not measured", "physical_microphone": "not measured",
        "note": "Small preselected cohorts; language/control flags heuristic, not gold. See each frozen.json for enrollment and policy.",
    }
    write_json(private_path(args.out), result)
    print(json.dumps(result["all"]))


if __name__ == "__main__":
    main()
