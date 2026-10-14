"""Independent silver rescore of saved acoustic/phonetic records, no inference.

Uses U-eval's reviewed reference policy, recomputing references after excluding
every scored/upstream engine family. Private scored rows stay on D:. No gold or
genuine-wrong claims. R date split and language strata stay separate.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from contextvoice.eval.metrics import score_text

ROOT = Path("D:/contextvoice-data")


def storage(value):
    path = Path(value).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("private data requires D:/contextvoice-data")
    return path


def rows(path):
    return [
        json.loads(line)
        for line in storage(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def score_saved(items, candidates, sources, reference_factory, *, policy):
    indexed = {item["id"]: item for item in items}
    buckets, private = defaultdict(Counter), []
    for row in candidates:
        item = indexed.get(row["id"])
        if item is None:
            continue
        language = row.get("language", item.get("language", "undetermined"))
        bucket = buckets[(row["arm"], row.get("split", item.get("split")), language)]
        bucket["saved_items"] += 1
        bucket["status_" + row["status"]] += 1
        if row["status"] == "skipped":
            bucket["excluded_unsupported_language"] += 1
            continue
        excluded = sorted(
            set(row.get("reference_exclude_families", [])) | {row.get("engine_family", "unknown")}
        )
        reference = reference_factory(item, sources, exclude_families=excluded, policy=policy)
        if reference["label_tier"] != "silver":
            bucket["excluded_no_independent_silver"] += 1
            continue
        output = row["text"] if row["status"] == "ok" else ""
        metrics = score_text(reference["text"], output, reference["target_terms"], [])
        bucket["scored_items"] += 1
        for name in ("target_hits", "target_count", "word_errors", "reference_words"):
            bucket[name] += getattr(metrics, name)
        bucket["silver_disagreements"] += metrics.word_errors > 0
        private.append(
            {
                "id": row["id"],
                "arm": row["arm"],
                "language": language,
                "split": row.get("split"),
                "reference": reference,
                "excluded_families": excluded,
                "text": row["text"],
                "status": row["status"],
            }
        )
    summary = []
    for (arm, split, language), counts in sorted(buckets.items()):
        summary.append(
            {
                "arm": arm,
                "split": split,
                "language": language,
                **dict(counts),
                "silver_term_accuracy": counts["target_hits"] / counts["target_count"]
                if counts["target_count"]
                else None,
                "silver_wer": counts["word_errors"] / counts["reference_words"]
                if counts["reference_words"]
                else None,
                "genuine_wrong_changes": None,
            }
        )
    return {
        "reference_policy": policy,
        "label_tier": "silver_unsupervised_not_gold",
        "coverage_policy": "per-arm source/upstream-family exclusions; varying-coverage strata; not paired population accuracy",
        "strata": summary,
        "genuine_wrong_changes": None,
        "gold_status": "pending explicit user review",
        "cloud_calls": 0,
    }, private


def main():
    from contextvoice.eval.user_bakeoff import MEDOID_POLICY, SILVER_POLICY, silver_reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", default="D:/contextvoice-data/runs/s3-u-eval/items.jsonl")
    parser.add_argument("--sources", default="D:/contextvoice-data/runs/s3-u-eval/records.jsonl")
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", choices=[SILVER_POLICY, MEDOID_POLICY], default=SILVER_POLICY)
    args = parser.parse_args()
    candidates = [row for path in args.records for row in rows(path)]
    summary, private = score_saved(
        rows(args.items), candidates, rows(args.sources), silver_reference, policy=args.policy
    )
    output = storage(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "scored.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in private), encoding="utf-8"
    )
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:  # noqa: BLE001 -- source errors can contain private transcripts.
        print("Silver rescore unavailable; error sanitized. Check U-eval dependency and D: paths.")
        raise SystemExit(1) from None
