"""One-command offline saved-output silver/gold intent rescore; no model calls."""

from __future__ import annotations

import argparse
import json

from intent_eval_common import private_path, read_json, read_jsonl, score, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--silver", help="Independent per-clip silver JSONL overlay")
    parser.add_argument("--reviews", help="Completed user-review schema-v1 JSON")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.prepared)
    if args.silver:
        references = {r["id"]: r for r in read_jsonl(args.silver)}
        for row in rows:
            if row["id"] in references:
                row["reference"] = references[row["id"]]
                row["term_inventory"] = list(dict.fromkeys(row["term_inventory"] + references[row["id"]].get("target_terms", [])))
    records = [r for path in args.records for r in read_jsonl(path) if r.get("output_kind") == "agent_identifiers"]
    models = sorted({r["model"] for r in records})
    reviews = read_json(args.reviews) if args.reviews else None
    if reviews is not None and (reviews.get("schema_version") != 1 or not isinstance(reviews.get("reviews"), dict)):
        raise ValueError("unsupported review schema")
    summary = score(rows, records, models=models, gold_reviews=reviews)
    write_json(private_path(args.output), summary)
    print(json.dumps({"records_n": len(records), "label_tier": summary["label_tier"],
                      "scored_clip_n_per_arm": sorted({r["scored_n"] for r in summary["results"] if r["language_group"] == "all"}),
                      "silver_to_gold": summary["silver_to_gold"]}))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - prevent private payloads in CLI tracebacks
        raise SystemExit("intent rescore failed; details suppressed to protect private inputs") from None
