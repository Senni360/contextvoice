"""Context-bearing R/U saved-output gate replay; offline, aggregate logs only."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from proposal_gate_replay import DEFAULT_OUT, PROVENANCE, ROOT, aggregate, read, rows, storage, write
from contextvoice.resolve.proposal_gate import GateConfig, detect_clip_language, gate


def contextual(item):
    provenance = item.get("context_provenance", {})
    messages = provenance.get("messages", [])
    if not messages or provenance.get("message_count", 0) <= 0:
        return False
    if provenance.get("sent_text_as_reference") is not False:
        raise ValueError("context provenance must exclude sent-message references")
    cutoff = datetime.fromisoformat(provenance["cutoff_at"].replace("Z", "+00:00"))
    if cutoff.tzinfo is None:
        raise ValueError("context cutoff must have timezone")
    for message in messages:
        timestamp = datetime.fromisoformat(message["created_at"].replace("Z", "+00:00"))
        if timestamp.tzinfo is None or timestamp >= cutoff:
            raise ValueError("current or future context cannot enter gate")
    return True


def clip_language(item, heard):
    # R's published label is heuristic, not gold; no labels/model proposals used.
    value = item.get("language_hint", item.get("language", ""))
    aliases = {"english": "en", "en-us": "en", "dutch": "nl", "nl-nl": "nl",
               "undetermined": "unknown", "und": "unknown"}
    value = aliases.get(value, value)
    if value in {"en", "nl", "mixed", "unknown"}:
        return value, "corpus_language_heuristic"
    return detect_clip_language(heard), "proposal_gate_functionwords_v1"


def replay(items, records, context_loader, *, raw_arm="app-original", proposal_arms=None):
    index = {(str(r["id"]), r["arm"]): r for r in records}
    by_id = {str(item["id"]): item for item in items}
    eligible = {identifier for identifier, item in by_id.items() if contextual(item)}
    selected_arms = set(proposal_arms or {r["arm"] for r in records
                                         if r["arm"] != raw_arm and r.get("engine_family") != "app"})
    selected_arms.discard(raw_arm)
    results, saved, counters = defaultdict(list), [], Counter()
    for arm in sorted(selected_arms):
        for identifier in sorted(eligible):
            item = by_id[identifier]
            raw, proposal = index.get((identifier, raw_arm)), index.get((identifier, arm))
            raw_ok = raw is not None and raw.get("status") in {"ok", "success"} and isinstance(raw.get("text"), str)
            if not raw_ok:
                # Preserve denominator with failed output rather than inventing a raw baseline.
                counters["missing_raw_baseline"] += 1
            heard = raw["text"] if raw_ok else ""
            language, detector = clip_language(item, heard)
            config = replace(GateConfig(), language={"en": "en-us", "nl": "nl"}.get(language, "und"))
            ok = raw_ok and proposal is not None and proposal.get("status") in {"ok", "success"} and isinstance(proposal.get("text"), str)
            context = context_loader(item) if ok else None
            result = gate(heard, proposal["text"] if ok else heard, context, config=config)
            family = (proposal or {}).get("engine_family", "unknown")
            dependencies = set((proposal or {}).get("reference_exclude_families", [])) | {family}
            dependencies |= set((raw or {}).get("reference_exclude_families", [])) | {(raw or {}).get("engine_family", "unknown")}
            output = {"id": item["id"], "arm": "gate-" + raw_arm + "-to-" + arm,
                      "engine_family": family, "reference_exclude_families": sorted(dependencies),
                      "reference_vote": False, "hints": True, "text": result.text,
                      "raw_text": heard, "raw_arm": raw_arm, "proposal_arm": arm,
                      "status": "ok" if ok else "failed", "fallback": not ok,
                      "split": item.get("split"), "label_tier": "pending_silver",
                      "language_stratum": language, "language_provenance": detector,
                      "context_scope": "strictly_prior", "context_id": item.get("context_id"),
                      "client_latency_ms": result.latency_ms, "latency_kind": "offline_gate_cpu_component",
                      "gate": result.to_dict()}
            saved.append(output)
            results[(arm, item.get("split", "unknown"), language)].append(result)
            counters["successes" if ok else "failures"] += 1
    summary = {"items_in_corpus": len(items), "context_bearing_items": len(eligible),
               "excluded_no_prior_context": len(items) - len(eligible),
               "saved_records": len(saved), "status_counts": dict(counters),
               "raw_arm": raw_arm, "proposal_arms": sorted(selected_arms),
               "strata": [{"proposal_arm": arm, "split": split, "language": language,
                           **aggregate(group)} for (arm, split, language), group in sorted(results.items())],
               "threshold_provenance": PROVENANCE,
               "base_config": asdict(GateConfig()),
               "accuracy": "not scored here; independent leave-family-out silver or future gold required",
               "genuine_wrong_changes": "not measured: user-gold review pending",
               "language_note": "Heuristic strata, not human language gold; English-forced Dutch accuracy not scored. Mixed/unknown semantic phonetics abstain.",
               "network_calls": 0, "gpu_used": False, "spent_usd": 0}
    return saved, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT / "datasets/user-dictation-s3")
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--raw-arm", default="app-original")
    parser.add_argument("--proposal-arm", action="append")
    parser.add_argument("--observed-only", action="store_true",
                        help="Limit corpus to ids with a saved raw-arm record in this snapshot")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT / "real")
    args = parser.parse_args()
    try:
        corpus, output = storage(args.corpus), storage(args.output)
        items = rows(corpus / "manifest.jsonl")
        records = [row for path in args.records for row in rows(path)]
        if args.observed_only:
            ids = {str(row["id"]) for row in records if row["arm"] == args.raw_arm}
            items = [item for item in items if str(item["id"]) in ids]
        def context_loader(item):
            path = (corpus / "contexts" / (item["context_id"] + ".json")).resolve()
            if not path.is_relative_to(corpus):
                raise ValueError("context must stay within copied corpus")
            return read(path)
        saved, summary = replay(items, records, context_loader, raw_arm=args.raw_arm,
                                proposal_arms=args.proposal_arm)
        write(output / "records.jsonl", saved, jsonl=True)
        write(output / "summary.json", summary)
        print(json.dumps(summary, ensure_ascii=True))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
