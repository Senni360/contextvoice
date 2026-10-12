"""Freeze nonpilot full-coding DEV acoustics with deterministic repo/voice coverage."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from baselines_freeze import freeze
from baselines_harness import d_path, digest, file_digest, utc_now, write_json
from baselines_holdout import request_key


def select_dev(full: list[dict], pilot: list[dict], count: int, seed: int):
    observed = {
        request_key(row[key]) for row in pilot for key in ("text", "spoken") if row.get(key)
    }
    buckets = defaultdict(list)
    excluded = []
    for row in full:
        if row["split"] != "dev":
            continue
        if any(request_key(row[key]) in observed for key in ("text", "spoken") if row.get(key)):
            excluded.append(row["id"])
            continue
        buckets[(row["context_id"], row["speaker"])].append(row)
    for rows in buckets.values():
        rows.sort(key=lambda row: digest([seed, row["id"]]))
    groups = sorted(buckets, key=lambda group: digest([seed, *group]))
    selected = []
    while len(selected) < count and any(buckets.values()):
        for group in groups:
            if buckets[group]:
                selected.append(buckets[group].pop(0))
            if len(selected) == count:
                break
    if len(selected) != count:
        raise ValueError("insufficient overlap-free DEV rows")
    return selected, excluded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")
    full_manifest, pilot_manifest = args.full / "manifest.jsonl", args.pilot / "manifest.jsonl"
    full = [json.loads(line) for line in full_manifest.read_text(encoding="utf-8").splitlines()]
    pilot = [json.loads(line) for line in pilot_manifest.read_text(encoding="utf-8").splitlines()]
    selected, excluded = select_dev(full, pilot, args.count, args.seed)
    output = d_path(args.output)
    raw = ("\n".join(json.dumps(row, ensure_ascii=False) for row in selected) + "\n").encode()
    freeze(args.full, output, selected_manifest=raw)
    write_json(
        output / "cohort-policy.json",
        {
            "frozen_at": utc_now(),
            "seed": args.seed,
            "count": len(selected),
            "method": "round-robin context_id/speaker buckets; SHA256(seed,id) within buckets",
            "split": "dev",
            "pilot_role": "ALL pilot rows are development/smoke",
            "overlap_policy": "exclude normalized written OR spoken matches to ANY pilot request",
            "selected_ids": [row["id"] for row in selected],
            "excluded_overlap_ids": excluded,
            "repos": dict(Counter(row["context_id"] for row in selected)),
            "voices": dict(Counter(row["speaker"] for row in selected)),
            "full_manifest_sha256": file_digest(full_manifest),
            "pilot_manifest_sha256": file_digest(pilot_manifest),
            "reference_role": "sampling overlap audit and scoring only; no TEST selection",
        },
    )
    print(f"Frozen {len(selected)} nonpilot DEV rows: {output}")


if __name__ == "__main__":
    main()
