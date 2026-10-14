"""Build the W common-reference silver overlay using reviewed U agreement policy."""

from __future__ import annotations

import argparse
import json
from collections import Counter

from intent_eval_common import read_jsonl, write_json, write_jsonl


def main():
    # The lead integrates this reviewed dependency; do not copy/merge worker code.
    from contextvoice.eval.user_bakeoff import silver_reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--source-records", required=True)
    parser.add_argument("--models", nargs="+", default=["openai/gpt-6.1-sol", "anthropic/claude-sonnet-5.5"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows, sources = read_jsonl(args.prepared), read_jsonl(args.source_records)
    excluded = {m.split("/", 1)[0] for m in args.models} | {"app"}
    references = []
    for row in rows:
        reference = silver_reference({"id": row["id"], "context_terms": row["term_inventory"],
                                      "language": row.get("language", "unknown"), "original_text": row["raw"]}, sources,
                                     exclude_families=excluded | set(row["reference_exclude_families"]))
        reference.update(split=row["split"], language_group=row["language_group"])
        references.append(reference)
    write_jsonl(args.output, references)
    summary = {"items_n": len(rows), "silver_n": sum(r["label_tier"] == "silver" for r in references),
               "strata": dict(Counter(r["split"] + ":" + r["language_group"] + ":" + r["label_tier"] for r in references)),
               "targets_n": sum(len(r["target_terms"]) for r in references),
               "excluded_families": sorted(excluded), "source_records_n": len(sources),
               "gold": "pending_user_review", "genuine_wrong_changes": None}
    write_json(args.output + ".summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - prevent private payloads in CLI tracebacks
        raise SystemExit("intent silver overlay failed; details suppressed to protect private inputs") from None
