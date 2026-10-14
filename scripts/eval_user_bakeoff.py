"""Select, run, freeze, and independently score the private sprint-3 bakeoff.

All printed output is aggregate-only. Private text is confined to D: artifacts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.eval.user_bakeoff import (
    MEDOID_POLICY,
    SILVER_POLICY,
    digest,
    load_item_context,
    private_path,
    read_jsonl,
    run_arms,
    scheduled_cohort,
    select_items,
    silver_reference,
    summarize,
    utc_now,
    validate_arms,
    write_json,
    write_jsonl,
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["select", "extend-dev", "run-dev", "freeze-test", "run-test", "score"]
    )
    parser.add_argument(
        "--manifest", default=r"D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl"
    )
    parser.add_argument("--output", default=r"D:\contextvoice-data\runs\s3-u-eval")
    parser.add_argument("--arms", help="D: JSON list of engine arms (required for select)")
    parser.add_argument("--dev-count", type=int, default=12)
    parser.add_argument("--test-count", type=int, default=24)
    parser.add_argument("--max-duration", type=float, default=45)
    parser.add_argument("--test-arms", nargs="+", help="Viable arm names chosen using dev only")
    parser.add_argument(
        "--comparison-arms", nargs="+", help="Predeclared common-cohort test comparison arms"
    )
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--silver-policy", choices=[SILVER_POLICY, MEDOID_POLICY])
    args = parser.parse_args(argv)
    output = private_path(args.output)
    manifest = private_path(args.manifest)
    plan_path = output / "selection.json"
    freeze_path = output / "frozen.json"
    items_path = output / "items.jsonl"
    if args.action == "select":
        if not args.arms or min(args.dev_count, args.test_count) < 0:
            parser.error("select requires --arms and nonnegative counts")
        arms = json.loads(private_path(args.arms).read_text(encoding="utf-8-sig"))
        validate_arms(arms)
        selected = select_items(
            read_jsonl(manifest),
            dev_count=args.dev_count,
            test_count=args.test_count,
            max_duration_s=args.max_duration,
        )
        for item in selected:
            context = load_item_context(item, manifest.parent)
            item["context_terms"] = [term.text for term in context.terms]
            item["has_prior_context"] = bool(context.terms or context.summary or context.snippets)
        plan = {
            "schema_version": 1,
            "created_at": utc_now(),
            "manifest": str(manifest),
            "manifest_sha256": digest(read_jsonl(manifest)),
            "arms": arms,
            "selection_ids": [i["id"] for i in selected],
            "items_digest": digest(selected),
            "selection_policy": "deterministic_id_hash; duration cap; provisional-control quota; R date split unchanged",
        }
        if plan_path.exists() or items_path.exists():
            parser.error(
                "selection already exists; use a new output directory rather than mutate a cohort"
            )
        write_jsonl(items_path, selected)
        write_json(plan_path, plan)
        print(
            json.dumps(
                {
                    "selected": len(selected),
                    "dev": sum(i["split"] == "dev" for i in selected),
                    "test": sum(i["split"] == "test" for i in selected),
                }
            )
        )
        return 0
    plan = json.loads(plan_path.read_text(encoding="utf-8-sig"))
    items = read_jsonl(items_path)
    if digest(items) != plan["items_digest"]:
        parser.error("selected items changed after selection")
    if args.action == "extend-dev":
        if freeze_path.exists() or not args.arms:
            parser.error("extend-dev requires --arms and must precede the test freeze")
        additional = json.loads(private_path(args.arms).read_text(encoding="utf-8-sig"))
        validate_arms([*plan["arms"], *additional])
        before = digest(plan)
        write_json(output / f"selection-before-{before[:12]}.json", plan)
        plan["arms"].extend(additional)
        plan.setdefault("dev_amendments", []).append(
            {
                "created_at": utc_now(),
                "previous_digest": before,
                "added_arms": [a["name"] for a in additional],
            }
        )
        write_json(plan_path, plan)
        print(json.dumps({"added_dev_arms": len(additional)}))
        return 0
    if args.action == "freeze-test":
        if freeze_path.exists():
            parser.error("test policy already frozen; cannot change after test")
        if not args.test_arms:
            parser.error("freeze-test requires --test-arms chosen from dev results")
        arms = [a for a in plan["arms"] if a["name"] in args.test_arms]
        if {a["name"] for a in arms} != set(args.test_arms):
            parser.error("unknown test arm")
        if set(args.comparison_arms or []) - set(args.test_arms):
            parser.error("comparison arms must be frozen test arms")
        records = read_jsonl(output / "records.jsonl")
        if any(r.get("split") == "test" and r.get("arm") != "app-original" for r in records):
            parser.error("test outputs already exist; cannot retrospectively freeze")
        if any(
            not any(r["arm"] == a["name"] and r["status"] == "ok" for r in records) for a in arms
        ):
            parser.error("each test arm must have a successful dev call")
        freeze = {
            "created_at": utc_now(),
            "selection_digest": digest(plan),
            "arms": arms,
            "silver_policy": args.silver_policy or SILVER_POLICY,
            "comparison_arms": args.comparison_arms or args.test_arms,
            "test_ids": [i["id"] for i in items if i["split"] == "test"],
            "dev_records_digest": digest(records),
            "policy": "viable on dev, frozen before test",
        }
        write_json(freeze_path, freeze)
        print(json.dumps({"frozen_arms": len(arms), "test_items": len(freeze["test_ids"])}))
        return 0
    if args.action in {"run-dev", "run-test"}:
        split = "dev" if args.action == "run-dev" else "test"
        arms = plan["arms"]
        if split == "test":
            if not freeze_path.exists():
                parser.error("freeze-test must precede run-test")
            frozen = json.loads(freeze_path.read_text(encoding="utf-8-sig"))
            if frozen["selection_digest"] != digest(plan):
                parser.error("selection changed after test freeze")
            arms = frozen["arms"]
        result = run_arms(
            [i for i in items if i["split"] == split],
            arms,
            Path(plan["manifest"]).parent,
            output,
            allow_cloud=args.allow_cloud,
        )
        print(json.dumps(result))
        return 0
    records = read_jsonl(output / "records.jsonl")
    policy = args.silver_policy or (
        json.loads(freeze_path.read_text())["silver_policy"]
        if freeze_path.exists()
        else SILVER_POLICY
    )
    if freeze_path.exists() and policy != json.loads(freeze_path.read_text())["silver_policy"]:
        parser.error("silver policy is frozen before test")
    frozen = json.loads(freeze_path.read_text()) if freeze_path.exists() else None
    summary, scored = summarize(
        items,
        records,
        policy=policy,
        scheduled_ids=scheduled_cohort(items, plan["arms"], frozen),
        comparison_arms=frozen.get("comparison_arms") if frozen else None,
    )
    summary["input_records_digest"] = digest(records)
    summary["test_policy_frozen"] = frozen is not None
    summary["evaluation_phase"] = "frozen_test" if frozen else "dev_policy_selection"
    summary["created_at"] = utc_now()
    write_json(output / "summary.json", summary)
    write_json(output / f"summary.{policy}.json", summary)
    write_jsonl(output / "scored.jsonl", scored)
    write_jsonl(
        output / "silver-source-records.jsonl",
        [r for r in records if r.get("reference_vote") is True],
    )
    write_jsonl(
        output / "silver.jsonl", [silver_reference(i, records, policy=policy) for i in items]
    )
    # Each source arm receives a different, independent reference. Publish these too.
    write_jsonl(
        output / "silver-by-arm.jsonl",
        [
            {
                "id": r["id"],
                "arm": r["arm"],
                "label_tier": r["label_tier"],
                "text": r["reference_text"],
                "target_terms": r["target_terms"],
                "provenance": r["reference_provenance"],
            }
            for r in scored
        ],
    )
    print(
        json.dumps(
            {
                "arms": len(summary["arms"]),
                "scored_records": len(scored),
                "common_reference_items": summary["common_reference_items"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:  # noqa: BLE001 -- suppress private exception payloads.
        # Provider exceptions can contain request input. Never stringify or traceback.
        print(json.dumps({"status": "failed", "error_kind": type(error).__name__}))
        raise SystemExit(1) from None
