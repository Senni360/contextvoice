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
    SILVER_POLICY,
    digest,
    gold_references,
    private_path,
    read_jsonl,
    silver_gold_agreement,
    silver_reference,
    summarize,
    write_json,
    write_jsonl,
)


def load_saved_outputs(paths: list[Path], clip_ids: set[str]) -> list[dict]:
    """Accept the shared contract and common worker JSONL field aliases."""
    candidates = []
    for path in sorted(set(paths)):
        occurrences = {}
        for row in read_jsonl(private_path(path)):
            if row.get("output_kind") == "agent_identifiers":
                continue  # separate intent scoring, never transcript WER
            item_id = row.get("id", row.get("clip_id", row.get("item_id")))
            arm = row.get("arm", row.get("path_name", row.get("variant_id", row.get("engine"))))
            text = row.get("text", row.get("output_text", row.get("hypothesis")))
            if (
                item_id is None
                or str(item_id) not in clip_ids
                or not arm
                or not isinstance(text, str)
            ):
                continue
            # Avoid accepting score/reference/provenance artifacts as engine outputs.
            if (
                "counts" in row
                or row.get("label_tier") == "gold"
                or "provenance" in row
                and "status" not in row
            ):
                continue
            repeat = row.get("repeat")
            if repeat is not None:
                arm = f"{arm}#repeat={repeat}"
            occurrence = occurrences.get((str(item_id), arm), 0)
            occurrences[(str(item_id), arm)] = occurrence + 1
            if occurrence:
                arm = f"{arm}#saved={occurrence + 1}"
            normalized = {
                **row,
                "id": str(item_id),
                "arm": str(arm),
                "text": text,
                "status": row.get("status", "ok"),
                "source_file": str(path),
            }
            candidates.append(normalized)
    # Preserve every saved run instead of choosing a favorable retry. Namespace
    # whole arms if any of their overlapping outputs differ across source files.
    seen, conflicts = {}, set()
    for row in candidates:
        key = (row["id"], row["arm"])
        if key in seen and any(seen[key].get(k) != row.get(k) for k in ("text", "status")):
            conflicts.add(row["arm"])
        seen[key] = row
    result = {}
    for row in candidates:
        if row["arm"] in conflicts:
            source = Path(row["source_file"])
            namespace = "/".join(source.parts[-3:])
            row = {**row, "arm": f"{row['arm']} @ {namespace}"}
        result.setdefault((row["id"], row["arm"]), row)
    return list(result.values())


def rescore_saved_intent(
    paths: list[Path],
    reviews: dict,
    clip_ids: set[str],
    output: Path,
    *,
    items: list[dict],
    source_records: list[dict],
    policy: str,
) -> dict:
    """Route W identifier predictions to W's offline metric, never transcript WER."""
    grouped = {}
    orphan_files = 0
    for path in paths:
        records = [r for r in read_jsonl(path) if r.get("output_kind") == "agent_identifiers"]
        if not records:
            continue
        prepared = next(
            (
                parent / "prepared.jsonl"
                for parent in path.parents
                if (parent / "prepared.jsonl").is_file()
            ),
            None,
        )
        if prepared is None:
            orphan_files += 1
            continue
        grouped.setdefault(prepared, []).extend(records)
    if not grouped:
        return {
            "status": "no_saved_intent" if not orphan_files else "missing_prepared_inputs",
            "orphan_files": orphan_files,
        }
    try:
        from intent_eval_common import score
    except ImportError:
        return {
            "status": "unavailable",
            "reason": "W offline intent scorer not integrated",
            "groups": len(grouped),
        }
    results = []
    by_id = {str(item["id"]): item for item in items}
    for prepared, records in sorted(grouped.items()):
        rows = [r for r in read_jsonl(private_path(prepared)) if str(r["id"]) in clip_ids]
        # Copy duplicates of the same file/row are harmless; different predictions
        # retain explicit failure rather than selecting whichever matches gold.
        unique = {}
        for record in records:
            key = (record["id"], record["model"], record["mode"])
            if key in unique and unique[key] != record:
                raise ValueError("conflicting intent predictions in one frozen cohort")
            unique[key] = record
        models = sorted({r["model"] for r in records})
        common_exclusions = {model.split("/", 1)[0] for model in models}
        for row in rows:
            exclusions = set(row.get("reference_exclude_families", [])) | common_exclusions
            for record in records:
                if str(record["id"]) == str(row["id"]):
                    exclusions.update(record.get("reference_exclude_families", []))
            row["reference"] = silver_reference(
                by_id[str(row["id"])], source_records, exclude_families=exclusions, policy=policy
            )
            row["term_inventory"] = list(
                dict.fromkeys([*row.get("term_inventory", []), *row["reference"]["target_terms"]])
            )
        summary = score(
            rows,
            list(unique.values()),
            models=models,
            gold_reviews=reviews,
        )
        target = (
            output
            / "intent"
            / (prepared.parent.name + "-" + digest(str(prepared))[:8])
            / "summary.json"
        )
        write_json(target, summary)
        write_jsonl(target.parent / "silver-overlay.jsonl", [row["reference"] for row in rows])
        results.append(
            {
                "prepared": str(prepared),
                "summary": str(target),
                "review_pack_cohort_items": len(rows),
                "independent_silver_overlay_items": sum(
                    row["reference"]["label_tier"] == "silver" for row in rows
                ),
            }
        )
    return {
        "status": "rescored",
        "groups": results,
        "orphan_files": orphan_files,
        "metric_kind": "identifier_agreement_proxy_not_transcript_wer",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", default=r"D:\contextvoice-data\user-review\pack.json")
    parser.add_argument("--reviews", default=r"D:\contextvoice-data\user-review\reviews.json")
    parser.add_argument(
        "--manifest", default=r"D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl"
    )
    parser.add_argument("--records", nargs="+", help="Explicit JSONL files; overrides discovery")
    parser.add_argument("--runs-root", default=r"D:\contextvoice-data\runs")
    parser.add_argument("--output", default=r"D:\contextvoice-data\runs\s3-u-eval\gold")
    parser.add_argument(
        "--memory-path", default=r"D:\contextvoice-data\personal-memory\corrections.sqlite3"
    )
    parser.add_argument(
        "--skip-memory", action="store_true", help="Score only; skip review memory ingestion"
    )
    parser.add_argument("--frozen", default=r"D:\contextvoice-data\runs\s3-u-eval\frozen.json")
    parser.add_argument("--silver", default=r"D:\contextvoice-data\runs\s3-u-eval\silver.jsonl")
    parser.add_argument(
        "--silver-by-arm", default=r"D:\contextvoice-data\runs\s3-u-eval\silver-by-arm.jsonl"
    )
    parser.add_argument(
        "--silver-sources",
        default=r"D:\contextvoice-data\runs\s3-u-eval\silver-source-records.jsonl",
    )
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
        paths = [
            p
            for directory in root.glob("s3-*")
            if directory.is_dir()
            for p in directory.rglob("*.jsonl")
            if "gold" not in p.relative_to(directory).parts
            and not p.name.startswith(("silver", "scored", "spend"))
        ]
    records = load_saved_outputs(paths, clip_ids)
    saved_keys = {(str(r["id"]), r["arm"]) for r in records}
    for clip in pack["clips"]:
        variants = [
            {"id": "app-original", "text": clip.get("original_text", "")},
            *clip.get("variants", []),
        ]
        for variant in variants:
            if variant.get("output_kind") == "agent_identifiers":
                continue
            variant_id = variant["id"]
            if variant_id in {"v-app-raw", "app-original"}:
                arm = "app-original"
            elif variant_id in {"v-app-post", "app-post-processed"}:
                arm = "app-post-processed"
            else:
                arm = variant.get("label") or variant.get("source") or variant_id
            key = (str(clip["id"]), arm)
            if key not in saved_keys:
                records.append(
                    {
                        "id": str(clip["id"]),
                        "arm": arm,
                        "status": "ok",
                        "text": variant["text"],
                        "latency_kind": "not_measured",
                        "source_file": "review_pack_variant",
                        "review_variant_id": variant_id,
                        "review_variant_label": variant.get("label"),
                        "review_variant_source": variant.get("source"),
                    }
                )
                saved_keys.add(key)
    gold = gold_references(pack, reviews, items)
    # Only existing saved outputs are scheduled here. Explicit failure rows still
    # score as empty; arms never run on a review clip are reported as not saved.
    schedule = {
        arm: {str(r["id"]) for r in records if r["arm"] == arm}
        for arm in {r["arm"] for r in records}
    }
    summary, scored = summarize(items, records, gold=gold, scheduled_ids=schedule)
    summary.update(
        input_records_digest=digest(records),
        review_pack_digest=digest(pack),
        review_answers_digest=digest(reviews),
    )
    freeze = private_path(args.frozen)
    policy = (
        json.loads(freeze.read_text()).get("silver_policy", SILVER_POLICY)
        if freeze.exists()
        else SILVER_POLICY
    )
    silver_path = private_path(args.silver)
    silver_rows = read_jsonl(silver_path) if silver_path.exists() else None
    refs = {str(r["id"]): r for r in silver_rows} if silver_rows is not None else None
    if not freeze.exists() and silver_rows:
        policies = {r.get("provenance", {}).get("policy") for r in silver_rows}
        if len(policies) == 1 and None not in policies:
            policy = policies.pop()
    summary["silver_to_gold_agreement"] = silver_gold_agreement(
        items, records, gold, policy=policy, saved_references=refs
    )
    summary["silver_to_gold_agreement"]["source"] = (
        "saved_frozen_silver" if refs is not None else "recomputed_saved_outputs_no_silver_file"
    )
    by_arm_path = private_path(args.silver_by_arm)
    if by_arm_path.exists():
        by_arm = read_jsonl(by_arm_path)
        summary["silver_to_gold_agreement"]["by_scored_arm"] = {
            arm: silver_gold_agreement(
                items,
                records,
                gold,
                policy=policy,
                saved_references={str(r["id"]): r for r in by_arm if r["arm"] == arm},
            )
            for arm in sorted({r["arm"] for r in by_arm})
        }
    summary.update(
        review_pack_items=len(clip_ids),
        completed_gold_items=len(gold),
        saved_output_files=len(paths),
    )
    output = private_path(args.output)
    # Persist the saved-output scores before allowing any new learning side effect.
    write_json(output / "summary.json", summary)
    write_jsonl(output / "scored.jsonl", scored)
    write_jsonl(output / "gold.jsonl", gold.values())
    source_path = private_path(args.silver_sources)
    sources = (
        read_jsonl(source_path)
        if source_path.exists()
        else [r for r in records if r.get("reference_vote") is True]
    )
    summary["intent_rescore"] = rescore_saved_intent(
        paths, reviews, clip_ids, output, items=items, source_records=sources, policy=policy
    )
    memory_report = {"status": "skipped_by_request"}
    if not args.skip_memory:
        try:
            from contextvoice.context.personal_memory import PersonalMemory
            from contextvoice.data.correction_memory import ingest_review_pack
        except ImportError:
            memory_report = {"status": "unavailable", "reason": "X memory modules not integrated"}
        else:
            try:
                memory_report = {
                    "status": "ingested",
                    "report": ingest_review_pack(
                        PersonalMemory(private_path(args.memory_path)), pack, reviews
                    ),
                }
            except Exception as error:  # noqa: BLE001 -- private review payloads stay local.
                memory_report = {"status": "failed", "error_kind": type(error).__name__}
    summary.update(
        review_pack_items=len(clip_ids),
        completed_gold_items=len(gold),
        saved_output_files=len(paths),
        memory_ingestion=memory_report,
    )
    write_json(output / "summary.json", summary)
    print(
        json.dumps(
            {
                "completed_gold_items": len(gold),
                "arms": len(summary["arms"]),
                "saved_output_files": len(paths),
                "memory_status": memory_report["status"],
            }
        )
    )
    return 2 if memory_report["status"] == "failed" else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001 -- never print provider/private input details.
        print(json.dumps({"status": "failed", "error_kind": type(error).__name__}))
        raise SystemExit(1) from None
