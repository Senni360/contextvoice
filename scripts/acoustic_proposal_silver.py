"""Independent silver rescore of saved acoustic/phonetic records, no inference.

Recomputes strict exact-agreement references after excluding every scored and
upstream engine family. U-eval policies are optional after lead integration.
Private scored rows stay on D:. No gold or genuine-wrong claims. R date split and
language strata stay separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from contextvoice.eval.metrics import contains_term, normalize_words, score_text

ROOT = Path("D:/contextvoice-data")
STRICT_POLICY = "s3-acoustic-exact-independent-majority-v1"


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


def strict_reference(item, sources, *, exclude_families=(), policy=STRICT_POLICY):
    """Two-plus independent families, normalized exact match, strict majority.

    Every eligible context-free model in a family must agree or that family
    abstains. App/derived/hinted outputs cannot vote. Targets are only prior
    context terms whose exact spelling has at least two independent votes.
    """
    if policy != STRICT_POLICY:
        raise ValueError("unsupported strict reference policy")
    excluded = set(exclude_families) | {"app", "unknown"}
    families = defaultdict(list)
    for row in sources:
        family = row.get("engine_family", "unknown")
        if (
            row.get("id") == item["id"]
            and family not in excluded
            and row.get("status") == "ok"
            and row.get("reference_vote") is True
            and row.get("hints") is False
            and row.get("derived", False) is False
            and isinstance(row.get("text"), str)
            and normalize_words(row["text"])
        ):
            families[family].append(row)
    groups, votes, conflicting = defaultdict(list), {}, []
    for family, records in sorted(families.items()):
        forms = {tuple(normalize_words(record["text"])) for record in records}
        if len(forms) == 1:
            votes[family] = records
            groups[next(iter(forms))].append(family)
        else:
            conflicting.append(family)
    ordered = sorted(groups.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    winning = ordered[0][1] if ordered else []
    accepted = len(winning) >= 2 and len(winning) > len(votes) / 2
    provenance = {
        "policy": policy,
        "excluded_families": sorted(excluded),
        "available_families": sorted(votes),
        "conflicting_families": conflicting,
        "agreeing_families": winning if accepted else [],
        "app_text_used_as_label": False,
        "t3_sent_text_used_as_label": False,
        "confidence_kind": "unsupervised_agreement_not_probability",
    }
    if not accepted:
        return {
            "label_tier": "pending_silver",
            "text": "",
            "target_terms": [],
            "provenance": provenance,
        }
    candidates = [record for family in winning for record in votes[family]]
    representative = min(candidates, key=lambda record: (record["engine_family"], record["arm"]))
    terms = [
        term if isinstance(term, str) else term["text"] for term in item.get("context_terms", [])
    ]
    targets = [
        term
        for term in dict.fromkeys(terms)
        if contains_term(representative["text"], term)
        and sum(
            all(contains_term(record["text"], term) for record in votes[family])
            for family in winning
        )
        >= 2
    ]
    return {
        "label_tier": "silver",
        "text": representative["text"],
        "target_terms": targets,
        "provenance": provenance,
    }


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--items", default="D:/contextvoice-data/runs/s3-u-eval/items.jsonl")
    parser.add_argument("--sources", default="D:/contextvoice-data/runs/s3-u-eval/records.jsonl")
    parser.add_argument("--records", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--policy", choices=["strict-exact", "u-exact", "u-medoid"], default="strict-exact"
    )
    args = parser.parse_args()
    policy, factory = STRICT_POLICY, strict_reference
    if args.policy != "strict-exact":
        from contextvoice.eval.user_bakeoff import MEDOID_POLICY, SILVER_POLICY, silver_reference

        policy = SILVER_POLICY if args.policy == "u-exact" else MEDOID_POLICY
        factory = silver_reference
    candidates = [row for path in args.records for row in rows(path)]
    sources = rows(args.sources)
    summary, private = score_saved(rows(args.items), candidates, sources, factory, policy=policy)
    snapshot = json.dumps(sources, sort_keys=True)
    summary["source_records_digest"] = hashlib.sha256(snapshot.encode("utf-8")).hexdigest()
    summary["source_record_count"] = len(sources)
    summary["reference_scope"] = (
        "partial source-engine sweep snapshot; not final frozen-test scoring"
    )
    output = storage(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "source-snapshot.json").write_text(snapshot + "\n", encoding="utf-8")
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
