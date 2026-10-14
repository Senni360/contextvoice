"""One-command offline rescore of saved paths after explicit user review.

Discovers sprint-3 JSONL outputs and pack variants; makes zero provider calls.
Only completed nonempty actual_said answers are gold. Also syncs explicit review
actions/answers to personal memory when the X worker module is integrated.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.eval.user_bakeoff import (
    gold_references, private_path, read_jsonl, silver_gold_agreement, summarize, write_json, write_jsonl,
)


def load_saved_outputs(paths: list[Path], clip_ids: set[str]) -> list[dict]:
    """Accept the shared contract and common worker JSONL field aliases."""
    result = {}
    for path in sorted(set(paths)):
        for row in read_jsonl(private_path(path)):
            item_id = row.get("id", row.get("clip_id", row.get("item_id")))
            arm = row.get("arm", row.get("path_name", row.get("variant_id", row.get("engine"))))
            text = row.get("text", row.get("output_text", row.get("hypothesis")))
            if item_id is None or str(item_id) not in clip_ids or not arm or not isinstance(text, str):
                continue
            # Avoid accepting score/reference/provenance artifacts as engine outputs.
            if "counts" in row or row.get("label_tier") == "gold" or "provenance" in row and "status" not in row:
                continue
            normalized = {**row, "id": str(item_id), "arm": str(arm), "text": text,
                          "status": row.get("status", "ok"), "source_file": str(path)}
            key = (str(item_id), str(arm))
            if key in result:
                prior = result[key]
                if any(prior.get(k) != normalized.get(k) for k in ("text", "status")):
                    raise ValueError("conflicting saved variants; use explicit --records to select a run")
                continue
            result[key] = normalized
    return list(result.values())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", default=r"D:\contextvoice-data\user-review\pack.json")
    parser.add_argument("--reviews", default=r"D:\contextvoice-data\user-review\reviews.json")
    parser.add_argument("--manifest", default=r"D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl")
    parser.add_argument("--records", nargs="+", help="Explicit JSONL files; overrides discovery")
    parser.add_argument("--runs-root", default=r"D:\contextvoice-data\runs")
    parser.add_argument("--output", default=r"D:\contextvoice-data\runs\s3-u-eval\gold")
    parser.add_argument("--memory-path", default=r"D:\contextvoice-data\personal-memory\corrections.sqlite3")
    parser.add_argument("--skip-memory", action="store_true", help="Score only; skip review memory ingestion")
    args = parser.parse_args(argv)
    pack = json.loads(private_path(args.pack).read_text(encoding="utf-8-sig"))
    reviews = json.loads(private_path(args.reviews).read_text(encoding="utf-8-sig"))
    clip_ids = {str(c["id"]) for c in pack["clips"]}
    items = [i for i in read_jsonl(private_path(args.manifest)) if str(i["id"]) in clip_ids]
    if {str(i["id"]) for i in items} != clip_ids:
        parser.error("pack clips missing from manifest; references cannot be aligned safely")
    from contextvoice.eval.user_bakeoff import load_item_context
    for item in items:
        context = load_item_context(item, private_path(args.manifest).parent)
        item["context_terms"] = [t.text for t in context.terms]
        item["has_prior_context"] = bool(context.terms or context.summary or context.snippets)
    if args.records:
        paths = [private_path(p) for p in args.records]
    else:
        root = private_path(args.runs_root)
        paths = [p for directory in root.glob("s3-*") if directory.is_dir()
                 for p in directory.rglob("*.jsonl")
                 if "gold" not in p.relative_to(directory).parts and not p.name.startswith(("silver", "scored", "spend"))]
    records = load_saved_outputs(paths, clip_ids)
    saved_keys = {(str(r["id"]), r["arm"]) for r in records}
    for clip in pack["clips"]:
        variants = [{"id": "app-original", "text": clip.get("original_text", "")}, *clip.get("variants", [])]
        for variant in variants:
            arm = variant["id"]
            key = (str(clip["id"]), arm)
            if key not in saved_keys:
                records.append({"id": str(clip["id"]), "arm": arm, "status": "ok", "text": variant["text"],
                                "latency_kind": "not_measured", "source_file": "review_pack_variant"})
                saved_keys.add(key)
    gold = gold_references(pack, reviews, items)
    summary, scored = summarize(items, records, gold=gold)
    summary["silver_to_gold_agreement"] = silver_gold_agreement(items, records, gold)
    memory_report = {"status": "skipped_by_request"}
    if not args.skip_memory:
        try:
            from contextvoice.context.personal_memory import PersonalMemory
            from contextvoice.data.correction_memory import ingest_review_pack
        except ImportError:
            memory_report = {"status": "unavailable", "reason": "X memory modules not integrated"}
        else:
            memory_report = {"status": "ingested", "report": ingest_review_pack(
                PersonalMemory(private_path(args.memory_path)), pack, reviews)}
    summary.update(review_pack_items=len(clip_ids), completed_gold_items=len(gold),
                   saved_output_files=len(paths), memory_ingestion=memory_report)
    output = private_path(args.output)
    write_json(output / "summary.json", summary)
    write_jsonl(output / "scored.jsonl", scored)
    write_jsonl(output / "gold.jsonl", gold.values())
    print(json.dumps({"completed_gold_items": len(gold), "arms": len(summary["arms"]),
                      "saved_output_files": len(paths), "memory_status": memory_report["status"]}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"status": "failed", "error_kind": type(error).__name__}))
        raise SystemExit(1) from None
