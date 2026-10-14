"""Freeze real contextual cohorts and save guarded correction/annotation variants."""

from __future__ import annotations

import argparse
from collections import Counter

from intent_eval_common import (
    BUDGET_USD,
    TAG,
    build_messages,
    digest,
    language_group,
    private_path,
    read_json,
    read_jsonl,
    validate_prior_context,
    write_json,
    write_jsonl,
)

from contextvoice.resolve.generative import GenerativeConfig, GenerativeResolver
from contextvoice.resolve.proposal_gate import gate
from contextvoice.types import ContextBundle, Term, Transcript


def correction_chat(messages, model, **kwargs):
    import json

    from contextvoice import llm

    messages = [dict(m) for m in messages]
    messages[0]["content"] += "\nPreserve the spoken language, including Dutch and code switching; never translate to English."
    if len(json.dumps(messages, ensure_ascii=False).encode()) > 7000:
        raise ValueError("correction request exceeds frozen byte budget")
    return llm.chat(messages, model, **kwargs)


def prepare_candidates(manifest, corpus_root, *, max_duration=45):
    rows, excluded = [], Counter()
    for item in manifest:
        if not item.get("original_text", "").strip():
            excluded["empty_raw"] += 1
            continue
        if item.get("duration_s", 0) > max_duration:
            excluded["duration_limit"] += 1
            continue
        row = {**item, "raw": item["original_text"]}
        try:
            path = private_path(corpus_root / "contexts" / (item["context_id"] + ".json"))
            if not path.is_relative_to(corpus_root):
                raise ValueError
            row["context"] = read_json(path)
            validate_prior_context(row)
            build_messages(row, "raw")
        except (ValueError, TypeError, KeyError, OSError):
            excluded["invalid_empty_nonprior_or_oversize_context"] += 1
            continue
        row["language_group"] = language_group(row)
        rows.append(row)
    return rows, dict(excluded)


def select_cohort(rows, dev_n, test_n):
    """Frozen deterministic language-balanced selection independent of labels."""
    selected = []
    for split, limit in (("dev", dev_n), ("test", test_n)):
        pools = {group: sorted((r for r in rows if r["split"] == split and r["language_group"] == group),
                               key=lambda r: (r["duration_s"], r["recorded_at"], r["id"]))
                 for group in ("english", "dutch", "mixed", "unknown")}
        while len([r for r in selected if r["split"] == split]) < limit and any(pools.values()):
            for pool in pools.values():
                if pool and len([r for r in selected if r["split"] == split]) < limit:
                    selected.append(pool.pop(0))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dev-n", type=int, default=4)
    parser.add_argument("--test-n", type=int, default=6)
    parser.add_argument("--max-duration", type=float, default=45)
    parser.add_argument("--ids-from", help="Restrict to a previously frozen shared JSONL cohort (e.g. U items.jsonl)")
    parser.add_argument("--correction-model", default="openai/gpt-6.1-sol")
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()
    manifest_path, output = private_path(args.manifest), private_path(args.output)
    if args.dev_n < 0 or args.test_n < 0 or args.dev_n + args.test_n > 40:
        raise ValueError("cohort size must be between 0 and 40")
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_jsonl(manifest_path)
    ids = {r["id"] for r in read_jsonl(args.ids_from)} if args.ids_from else None
    candidates, exclusions = prepare_candidates([r for r in manifest if ids is None or r["id"] in ids], manifest_path.parent,
                                                max_duration=args.max_duration)
    selected = select_cohort(candidates, args.dev_n, args.test_n)
    policy = {"format": "cv-agent-v1", "selection": "shortest-per-language-round-robin-prior-only-v1",
              "manifest_sha256": digest(read_jsonl(manifest_path)), "ids": [r["id"] for r in selected],
              "dev_n": args.dev_n, "test_n": args.test_n, "max_duration": args.max_duration,
              "correction_model": args.correction_model, "source_arm": "app-raw-unchecked"}
    if ids is not None:
        policy["shared_cohort_ids_digest"] = digest(sorted(ids))
    freeze_path = output / "cohort-freeze.json"
    if freeze_path.exists() and read_json(freeze_path) != policy:
        raise ValueError("cohort freeze mismatch; use a new output directory")
    write_json(freeze_path, policy)
    summary = {"eligible_context_n": len(candidates), "eligible_strata": dict(Counter(r["split"] + ":" + r["language_group"] for r in candidates)),
               "selected_n": len(selected), "selected_strata": dict(Counter(r["split"] + ":" + r["language_group"] for r in selected)),
               "excluded": exclusions, "label_tier": "pending_silver", "source_baseline": "Handy transcription_text, unchecked"}
    write_json(output / "selection-summary.json", summary)
    write_jsonl(output / "selected.jsonl", selected)
    if args.select_only:
        print(__import__("json").dumps(summary))
        return
    if not args.allow_cloud:
        raise ValueError("cloud corrections require --allow-cloud")
    prepared_path = output / "prepared.jsonl"
    saved = {row["id"]: row for row in read_jsonl(prepared_path)} if prepared_path.exists() else {}
    resolver = GenerativeResolver(allow_cloud=True, chat_fn=correction_chat, config=GenerativeConfig(
        model=args.correction_model, tag=TAG, budget_usd=BUDGET_USD, timeout=45, output_tokens=1024))
    rows = []
    for row in selected:
        if row["id"] in saved:
            rows.append(saved[row["id"]])
            continue
        context = row["context"]
        bundle = ContextBundle(summary=context.get("summary", ""), snippets=context.get("snippets", []),
                               terms=[Term(**t) if isinstance(t, dict) else Term(t) for t in context.get("terms", [])])
        result = resolver.resolve(Transcript(row["raw"], engine="app-raw-unchecked"), bundle)
        gated = gate(row["raw"], result.text, bundle)
        row.update(corrected=gated.text, proposed=result.text, gate_result=gated.to_dict(),
                   correction_status=result.status, correction_latency_ms=result.latency_ms,
                   correction_model=args.correction_model, correction_cost_usd=result.cost_usd,
                   reference_exclude_families=["app", args.correction_model.split("/", 1)[0]],
                   reference={"id": row["id"], "label_tier": "pending_silver", "target_terms": []},
                   term_inventory=list(dict.fromkeys(t.text for t in bundle.terms)))
        # Save every clip immediately. Private variants stay on D:, never stdout.
        rows.append(row)
        write_jsonl(prepared_path, rows)
    summary.update(correction_success_n=sum(r["correction_status"] == "ok" for r in rows),
                   corrections_changed_n=sum(r["proposed"] != r["raw"] for r in rows),
                   rejected_span_n=sum(sum(not d["accepted"] for d in r["gate_result"]["decisions"]) for r in rows))
    # Review/scoring consumes actual transcript variants, not the identifier-list
    # predictions. Annotation bodies remain reconstructable from saved evidence.
    write_jsonl(output / "transcript-variants.jsonl", [
        {"id": r["id"], "split": r["split"], "arm": "w:gated:" + args.correction_model,
         "engine_family": args.correction_model.split("/", 1)[0],
         "reference_exclude_families": r["reference_exclude_families"],
         "reference_vote": False, "derived": True, "text": r["corrected"],
         "status": "ok" if r["correction_status"] == "ok" else "failed",
         "fallback": r["correction_status"] != "ok", "output_kind": "transcript",
         "language": r.get("language", "unknown"), "language_mode": "preserve_original",
         "client_latency_ms": r["correction_latency_ms"], "latency_kind": "text_correction_client_wall"}
        for r in rows])
    write_json(output / "selection-summary.json", summary)
    print(__import__("json").dumps(summary))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - prevent private payloads in CLI tracebacks
        raise SystemExit("intent preparation failed; details suppressed to protect private inputs") from None
