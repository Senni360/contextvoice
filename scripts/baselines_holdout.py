"""Select full-synth test requests absent from ALL pilot smoke requests."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

from baselines_freeze import freeze
from baselines_harness import d_path, file_digest, utc_now, write_json


def request_key(text: str) -> str:
    # Conservative overlap exclusion across cosmetic punctuation/case variants.
    return re.sub(r"[^\w]+", "", unicodedata.normalize("NFKC", text).casefold())


def select_holdout(full_rows: list[dict], pilot_rows: list[dict]):
    observed = {
        request_key(row[key]) for row in pilot_rows for key in ("text", "spoken") if row.get(key)
    }
    selected, excluded = [], []
    for row in full_rows:
        if row["split"] != "test":
            continue
        overlap = any(
            request_key(row[key]) in observed for key in ("text", "spoken") if row.get(key)
        )
        (excluded if overlap else selected).append(row)
    if not selected:
        raise ValueError("no overlap-free full test rows available")
    return selected, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", type=Path, required=True, help="frozen full dataset directory")
    p.add_argument("--pilot", type=Path, required=True, help="frozen pilot dataset directory")
    p.add_argument("--output", type=Path, required=True, help="new D: dataset directory")
    args = p.parse_args()
    full_manifest, pilot_manifest = args.full / "manifest.jsonl", args.pilot / "manifest.jsonl"
    full = list(map(json.loads, full_manifest.read_text(encoding="utf-8").splitlines()))
    pilot = list(map(json.loads, pilot_manifest.read_text(encoding="utf-8").splitlines()))
    selected, excluded = select_holdout(full, pilot)
    raw = ("\n".join(json.dumps(row, ensure_ascii=False) for row in selected) + "\n").encode()
    output = d_path(args.output)
    freeze(args.full, output, selected_manifest=raw)
    policy = {
        "created_at": utc_now(),
        "full_manifest_sha256": file_digest(full_manifest),
        "pilot_manifest_sha256": file_digest(pilot_manifest),
        "pilot_role": "ALL rows development/smoke, regardless of split label",
        "policy": "full split=test; exclude any normalized text OR spoken matching any pilot row",
        "selected_ids": [r["id"] for r in selected],
        "excluded_overlap_ids": [r["id"] for r in excluded],
        "selected_count": len(selected),
        "excluded_overlap_count": len(excluded),
        "inference_policy": "do not run until development settings are fixed and saved",
        "labels_preserved": True,
    }
    write_json(output / "holdout-policy.json", policy)
    print(json.dumps({k: v for k, v in policy.items() if not k.endswith("_ids")}))


if __name__ == "__main__":
    main()
