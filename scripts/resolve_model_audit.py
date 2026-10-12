"""Offline replay of every model response through the unchanged frozen validator."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from resolve_model_compare import (
    FROZEN,
    OUTPUT,
    ROOT,
    audit,
    fixed_limits,
    ledger_rows,
    read_json,
    read_rows,
    requests,
)

from contextvoice import llm
from contextvoice.data.controls import write_json
from contextvoice.eval.manifest import load_manifest
from contextvoice.eval.metrics import contains_term
from contextvoice.resolve.controls import resolve_choices


def replay_row(row, evidence, ctx, limits):
    """Use saved raw text only; the transport mock forbids paid replay calls."""
    if row["status"] in ("selected", "invalid_response_base_fallback", "no_choices_no_call"):
        saved = llm.ChatResult(
            text=row["raw"],
            model=row.get("returned_model", row["model"]),
            cost_usd=row["cost_usd"],
            latency_ms=row["latency_ms"],
            usage=row.get("usage", {}),
        )
        with patch.object(llm, "chat", return_value=saved) as mocked:
            result = resolve_choices(evidence, ctx, row["model"], limits=limits)
        if mocked.call_count != (0 if row["status"] == "no_choices_no_call" else 1):
            raise ValueError("offline replay call/no-call mismatch")
        for key, value in asdict(result).items():
            if row.get(key) != value:
                raise ValueError(f"offline frozen response replay mismatch: {key}")
    else:
        if row["hypothesis"] != row["base"] or row["raw"] or row["choices"]:
            raise ValueError("failed/skipped call did not preserve base")


def target_options(base, prompt, targets):
    """Report actual offered target options separately from editable span coverage."""
    return [
        {
            "target": target,
            "already_in_base": contains_term(base, target),
            "offered_at": [
                {
                    "slot": index,
                    "range": slot["range"],
                    "heard": slot["heard"],
                    "option": option["index"],
                    "text": option["text"],
                }
                for index, slot in enumerate(prompt["slots"])
                for option in slot["options"]
                if contains_term(option["text"], target)
            ],
        }
        for target in targets
    ]


def plan_precedes_calls(plan, ledger):
    reserved = [entry["t"] for entry in ledger if entry["status"] == "reserved"]
    first = min(reserved) if reserved else None
    if first is not None and datetime.fromisoformat(plan["prepared_at"]).timestamp() >= first:
        raise ValueError("fixed protocol did not precede paid calls")
    return {
        "plan_prepared_at": plan["prepared_at"],
        "first_reservation_unix_s": first,
        "plan_precedes_all_paid_calls": True,
    }


def verify_ledger_models(rows, ledger):
    by_request = {}
    for entry in ledger:
        by_request.setdefault(entry["request_id"], []).append(entry)
    for row in rows:
        if row["ledger_request_id"]:
            entries = by_request[row["ledger_request_id"]]
            if any(
                entry["model"] != row["model"] or entry["tag"] != "resolver-models"
                for entry in entries
            ):
                raise ValueError("ledger model/tag does not match inference provenance")
            if row["status"] in ("selected", "invalid_response_base_fallback"):
                settled = [entry for entry in entries if entry["status"] == "settled"]
                if len(settled) != 1 or settled[0]["usage"] != row["usage"]:
                    raise ValueError("provider usage does not match settled ledger")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    # Independently reconciles fixed source hashes, exact prompts, metrics, and ledger.
    audit(args.frozen, args.output)
    freeze = read_json(args.frozen / "freeze.json")
    counts = Counter()
    coverage = {}
    all_rows = []
    for split in ("dev", "test"):
        references = {u.id: u for u in load_manifest(ROOT / "manifest.jsonl", split=split)}
        frozen_rows = [
            r
            for r in read_rows(args.frozen / f"{split}-rows.jsonl")
            if r["method"].endswith("resolver")
        ]
        coverage[split] = [
            {
                "id": row["id"],
                "method": row["method"],
                "base": row["base"],
                "targets": target_options(
                    row["base"], row["prompt_data"], references[row["id"]].target_terms
                ),
            }
            for row in frozen_rows
            if references[row["id"]].target_terms
        ]
        cases = {
            (source["id"], source["method"]): (evidence, ctx)
            for source, evidence, ctx, _ in requests(split, args.frozen, freeze)
        }
        for row in read_rows(args.output / f"{split}-rows.jsonl"):
            replay_row(row, *cases[row["id"], row["method"]], fixed_limits(freeze))
            counts[row["status"]] += 1
            all_rows.append(row)
    result = read_json(args.output / "audit.json")
    result["preregistration"] = plan_precedes_calls(
        read_json(args.output / "plan.json"), ledger_rows()
    )
    verify_ledger_models(all_rows, ledger_rows())
    result["model_tag_usage_ledger_provenance_verified"] = True
    result["offline_frozen_response_replays"] = sum(counts.values())
    result["replayed_statuses"] = dict(counts)
    result["frozen_target_option_coverage"] = {
        split: {
            "targets": sum(len(row["targets"]) for row in rows),
            "available_targets": sum(
                target["already_in_base"] or bool(target["offered_at"])
                for row in rows
                for target in row["targets"]
            ),
        }
        for split, rows in coverage.items()
    }
    write_json(args.output / "candidate-coverage.json", coverage)
    result["replay_note"] = (
        "No HTTP, ASR, GPU, or paid calls; exact frozen parser/veto/reconstruction replay."
    )
    write_json(args.output / "audit.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("offline_frozen_response_replays", "replayed_statuses", "tag_cost_usd")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
