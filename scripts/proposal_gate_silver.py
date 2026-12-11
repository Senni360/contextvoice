"""Score saved S-gate paths against independent-family agreement, never truth.

Uses context-free U source outputs only, excludes all upstream/scored families,
and requires >=2 agreeing families with a strict majority of eligible families.
No labels, current messages, transcripts or source outputs are passed to gate.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from proposal_gate_replay import ROOT, read, rows, storage, write
from contextvoice.eval.metrics import contains_term, normalize_words, score_text
from contextvoice.eval.user_bakeoff import language_score_supported


def independent_reference(source_records, excluded, terms, item):
    families = defaultdict(list)
    for row in source_records:
        family = row.get("engine_family", "unknown")
        if (family in excluded or family in {"app", "unknown"} or row.get("status") not in {"ok", "success"}
                or row.get("hints") is not False or row.get("reference_vote") is not True
                or not isinstance(row.get("text"), str) or not row["text"].strip()
                or not language_score_supported(item, row)):
            continue
        families[family].append(row)
    # Variants of one family never give multiple independent votes. Conflict abstains.
    votes = {family: values for family, values in families.items()
             if len({tuple(normalize_words(row["text"])) for row in values}) == 1}
    groups = defaultdict(list)
    for family, values in votes.items():
        groups[tuple(normalize_words(values[0]["text"]))].append(family)
    if not groups:
        return None
    best = max(groups.values(), key=len)
    if len(best) < 2 or len(best) <= len(votes) / 2:
        return None
    # Each agreeing family must itself be consistent about target spelling.
    targets = [term for term in dict.fromkeys(terms) if sum(
        all(contains_term(row["text"], term) for row in votes[family]) for family in best) >= 2]
    candidates = [row for family in sorted(best) for row in votes[family]]
    candidates.sort(key=lambda row: (-sum(contains_term(row["text"], t) for t in targets), row["arm"]))
    reference = candidates[0]["text"]
    targets = [term for term in targets if contains_term(reference, term)]
    return {"text": reference, "targets": targets, "families": sorted(best),
            "eligible_families": sorted(votes), "excluded_families": sorted(excluded),
            "label_tier": "silver", "policy": "independent_family_normalized_exact_majority_v1"}


def score(items, source_records, gated_records, term_loader):
    by_id = {str(item["id"]): item for item in items}
    source_by_id = defaultdict(list)
    for row in source_records:
        source_by_id[str(row["id"])].append(row)
    arms = defaultdict(list)
    for row in gated_records:
        if str(row["id"]) not in by_id:
            raise ValueError("gate output id absent from corpus")
        arms[row["arm"]].append(row)
    scored, summaries = [], {}
    for arm, outputs in sorted(arms.items()):
        excluded = set().union(*(set(row.get("reference_exclude_families", [])) |
                                 {row.get("engine_family", "unknown")} for row in outputs))
        strata = defaultdict(Counter)
        for output in outputs:
            identifier = str(output["id"])
            item, terms = by_id[identifier], term_loader(by_id[identifier])
            key = (output.get("split", "unknown"), output.get("language_stratum", "unknown"))
            counts = strata[key]
            counts["eligible_outputs"] += 1
            reference = independent_reference(source_by_id[identifier], excluded, terms, item)
            if reference is None:
                counts["reference_excluded_outputs"] += 1
                continue
            ok = output.get("status") in {"ok", "success"}
            text = output["text"] if ok else ""
            metrics = score_text(reference["text"], text, reference["targets"], terms)
            counts.update({key: getattr(metrics, key) for key in
                           ("target_hits", "target_count", "term_fa", "word_errors", "reference_words")})
            counts["scored_outputs"] += 1
            counts["scored_failures"] += not ok
            counts["silver_disagreements"] += normalize_words(text) != normalize_words(reference["text"])
            scored.append({"id": item["id"], "arm": arm, "split": output.get("split"),
                           "language_stratum": output.get("language_stratum"),
                           "label_tier": "silver", "reference": reference, "metrics": metrics.to_dict()})
        summaries[arm] = [{"split": split, "language": language, **dict(counts),
                           "term_acc": counts["target_hits"] / counts["target_count"] if counts["target_count"] else None,
                           "wer": counts["word_errors"] / counts["reference_words"] if counts["reference_words"] else None,
                           "excluded_families": sorted(excluded)}
                          for (split, language), counts in sorted(strata.items())]
    summary = {"label_tier": "silver", "arms": summaries, "scored_records": len(scored),
               "genuine_wrong_changes": None, "user_gold": "pending review",
               "limitations": ["Unsupervised agreement is not transcript truth.",
                               "Per-arm reference coverage and wording differ after excluding engine dependencies.",
                               "Only genuine prior-context clips appear in gate records; raw/post app baselines never vote.",
                               "English/Dutch/mixed/unknown strata remain separate; language detector is heuristic.",
                               "No time, audio, intent or safety measurement inferred from silver metrics."]}
    return scored, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "datasets/user-dictation-s3")
    parser.add_argument("--source-records", type=Path, required=True)
    parser.add_argument("--gate-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        corpus, output = storage(args.corpus), storage(args.output)
        items = rows(corpus / "manifest.jsonl")
        def term_loader(item):
            path = (corpus / "contexts" / (item["context_id"] + ".json")).resolve()
            if not path.is_relative_to(corpus):
                raise ValueError("context outside copied corpus")
            return [term["text"] for term in read(path).get("terms", []) if term.get("text")]
        scored, summary = score(items, rows(args.source_records), rows(args.gate_records), term_loader)
        write(output / "scored-private.jsonl", scored, jsonl=True)
        write(output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
