"""Diagnostic model swap on immutable resolver-controls v3 requests (no tuning)."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
from filelock import FileLock

from contextvoice import llm
from contextvoice.config import LOCKS_DIR
from contextvoice.data.controls import atomic_text, write_json
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.resolve.controls import (
    CHOICE_NOTE,
    LexicalConfig,
    choice_messages,
    lexical_rich,
    resolve_choices,
)
from contextvoice.resolve.resolver import Limits

REPO = Path(__file__).resolve().parents[1]
FROZEN = Path("D:/contextvoice-data/runs/resolver-controls/v3")
OUTPUT = Path("D:/contextvoice-data/runs/resolver-models")
ROOT = Path("D:/contextvoice-data/datasets/coding-controls")
MODELS = ("anthropic/claude-sonnet-4.5", "deepseek/deepseek-v3.2")
METHODS = ("context_rich_resolver", "biased_rich_resolver")
TAG, CAP = "resolver-models", 3.0


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def source_digest(path):
    """Git can convert Python LF to CRLF on checkout; hash executable text as LF."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def verify_frozen(frozen=FROZEN):
    """Remap only the old worker's repository prefix, preserving each frozen hash."""
    freeze = read_json(frozen / "freeze.json")
    for original, expected in freeze["source_hashes"].items():
        normalized = original.replace("\\", "/")
        marker = "/contextvoice-wt/resolver-controls/"
        path = REPO / normalized.split(marker, 1)[1] if marker in normalized else Path(original)
        # Two inherited Python files were frozen with LF and checked out as CRLF
        # by the rebase. Accept only byte-identical source after LF conversion;
        # prompt strings/data must still match the exact saved request hashes.
        if digest(path) != expected and not (
            path.suffix == ".py" and source_digest(path) == expected
        ):
            raise ValueError(f"frozen source changed: {path.name}")
    if object_hash(freeze["config"]) != object_hash(read_json(frozen / "config.json")):
        raise ValueError("frozen config changed")
    if hashlib.sha256(CHOICE_NOTE.encode()).hexdigest() != freeze["system_prompt_sha256"]:
        raise ValueError("frozen system prompt changed")
    if digest(frozen / "dev-report.json") != freeze["dev_report_sha256"]:
        raise ValueError("frozen DEV report changed")
    hashes = {str(frozen / "freeze.json"): digest(frozen / "freeze.json")}
    for split, expected in (("dev", 56), ("test", 69)):
        report = read_json(frozen / f"{split}-report.json")
        path = frozen / f"{split}-rows.jsonl"
        if digest(path) != report["rows_sha256"] or len(report["selected_ids"]) != expected:
            raise ValueError("frozen rows or selection changed")
        if split == "test" and report["selected_ids"] != freeze["heldout_ids"]:
            raise ValueError("frozen TEST IDs changed")
        hashes[str(path)] = digest(path)
        hashes[str(frozen / f"{split}-report.json")] = digest(frozen / f"{split}-report.json")
    return freeze, hashes


def fixed_limits(freeze):
    # Only paid accounting changes; model-facing budgets and timeout stay frozen.
    return replace(Limits(**freeze["config"]["limits"]), tag=TAG, budget_usd=CAP)


def requests(split, frozen, freeze):
    ctx = load_context(ROOT / "contexts/project.json")
    config = LexicalConfig(**freeze["config"]["lexical"])
    limits = fixed_limits(freeze)
    source = read_rows(frozen / f"{split}-rows.jsonl")
    selected_ids = read_json(frozen / f"{split}-report.json")["selected_ids"]
    by_key = {(r["id"], r["method"]): r for r in source}
    if len(by_key) != len(source) or set(by_key) != {
        (i, m) for i in selected_ids for m in (*METHODS, "base_unhinted", "biased_asr")
    }:
        raise ValueError("duplicate or missing frozen row")
    for identifier in selected_ids:
        for method in METHODS:
            row = by_key[identifier, method]
            evidence = lexical_rich(
                row["base"],
                ctx,
                biased=row["biased"] if method == METHODS[1] else None,
                config=config,
            )
            messages = choice_messages(evidence, ctx, limits)
            if json.loads(messages[1]["content"]) != row["prompt_data"]:
                raise ValueError("candidate inventory or prompt changed")
            yield row, evidence, ctx, messages


def prepare(frozen, output):
    freeze, hashes = verify_frozen(frozen)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    if path.exists():
        return validate_plan(frozen, output)
    # Public pricing only, through the shared client's fixed-price resolver.
    prices = {model: llm._pricing(model) for model in MODELS}
    bound, estimated = 0.0, 0.0
    prompt_hashes = {}
    for split in ("dev", "test"):
        hashes_for_split = []
        for row, _, _, messages in requests(split, frozen, freeze):
            hashes_for_split.append(
                {"id": row["id"], "method": row["method"], "sha256": object_hash(messages)}
            )
            input_bound = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 1024
            for price in prices.values():
                reserve = 2 * (
                    input_bound * price["prompt"]
                    + fixed_limits(freeze).output_tokens * price["completion"]
                    + price["request"]
                )
                bound += reserve
                estimated += (
                    (input_bound - 1024) / 4 * price["prompt"]
                    + 32 * price["completion"]
                    + price["request"]
                )
        prompt_hashes[split] = hashes_for_split
    plan = {
        "kind": "exposed-test-diagnostic-model-comparison",
        "prepared_at": datetime.now(UTC).isoformat(),
        "models": list(MODELS),
        "prices_per_token_usd": prices,
        "tag": TAG,
        "budget_usd": CAP,
        "global_budget_usd": llm.OPENROUTER_BUDGET_USD,
        "config": {"lexical": freeze["config"]["lexical"], "limits": asdict(fixed_limits(freeze))},
        "frozen_artifacts": hashes,
        "system_prompt": CHOICE_NOTE,
        "prompt_hashes": prompt_hashes,
        "conservative_sum_of_call_reservations_usd": bound,
        "rough_token_cost_estimate_usd": estimated,
        "runner_sha256": source_digest(Path(__file__)),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
        ).strip(),
        "order": "DEV56 both models/both inventories, then TEST69 both models/both inventories; no retuning",
    }
    write_json(path, plan)
    return plan


def validate_plan(frozen, output):
    _, hashes = verify_frozen(frozen)
    plan = read_json(output / "plan.json")
    if plan["frozen_artifacts"] != hashes or plan["runner_sha256"] != source_digest(Path(__file__)):
        raise ValueError("plan provenance changed")
    if plan["models"] != list(MODELS) or plan["tag"] != TAG or plan["budget_usd"] != CAP:
        raise ValueError("fixed model/accounting plan changed")
    freeze = read_json(frozen / "freeze.json")
    if (
        plan["config"]
        != {"lexical": freeze["config"]["lexical"], "limits": asdict(fixed_limits(freeze))}
        or plan["system_prompt"] != CHOICE_NOTE
    ):
        raise ValueError("fixed prompts/config changed")
    return plan


def ledger_rows():
    with llm._LEDGER_LOCK:
        llm._spent_unlocked()  # Fail closed on corrupt or non-finite entries.
        return (
            [r for r in read_rows(llm.LEDGER) if r.get("tag") == TAG] if llm.LEDGER.exists() else []
        )


def request_hash(model, messages, plan):
    return object_hash(
        {"model": model, "messages": messages, "config": plan["config"], "plan": object_hash(plan)}
    )


def validate_cached(prior, expected_hash):
    if prior["request_sha256"] != expected_hash:
        raise ValueError("cached request changed")
    payload = {k: v for k, v in prior.items() if k not in ("row_sha256", "reused_saved_call")}
    if prior["row_sha256"] != object_hash(payload):
        raise ValueError("cached result changed")


def infer(row, evidence, ctx, messages, model, limits, plan, prior=None, skip=None):
    key_hash = request_hash(model, messages, plan)
    if prior is not None:
        validate_cached(prior, key_hash)
        return {**prior, "reused_saved_call": True}
    result = {
        k: row[k]
        for k in ("id", "method", "group_id", "family", "split", "audio_sha256", "base", "biased")
    }
    result.update(
        model=model,
        request_sha256=key_hash,
        messages=messages,
        prompt_data=json.loads(messages[1]["content"]),
        reused_saved_call=False,
        ledger_request_id=None,
        cost_usd=0.0,
        latency_ms=None,
        raw="",
        choices=[],
        text=row["base"],
        status=skip or "pending",
    )
    if skip is None:
        before = {r["request_id"] for r in ledger_rows()}
        started = __import__("time").perf_counter()
        try:
            result.update(asdict(resolve_choices(evidence, ctx, model, limits=limits)))
        except (llm.BudgetExceeded, httpx.HTTPError, RuntimeError) as exc:
            result.update(status="call_error_base_fallback", error=type(exc).__name__)
            if isinstance(exc, httpx.HTTPStatusError):
                result["http_status"] = exc.response.status_code
        result["attempt_wall_ms"] = (__import__("time").perf_counter() - started) * 1000
        new = [r for r in ledger_rows() if r["request_id"] not in before]
        request_ids = {r["request_id"] for r in new}
        if len(request_ids) > 1:
            raise ValueError("concurrent same-tag calls: cannot attribute ledger")
        if new:
            result.update(
                ledger_request_id=next(iter(request_ids)),
                ledger_statuses=[r["status"] for r in new],
                cost_usd=sum(r["cost_usd"] for r in new),
                estimated_cost=any(r.get("estimated", False) for r in new),
            )
    result["hypothesis"] = result["text"]
    return result


def summary(rows):
    entries = {}
    for model in MODELS:
        for method in METHODS:
            group = [r for r in rows if r["model"] == model and r["method"] == method]
            metrics = [r["metrics"] for r in group]
            negatives = [m for m in metrics if m["target_count"] == 0]
            latency = [r["latency_ms"] for r in group if r.get("latency_ms") is not None]
            entries[f"{model}|{method}"] = {
                "clips": len(group),
                "negative_clips": len(negatives),
                "negative_insertion_clips": sum(m["term_fa"] > 0 for m in negatives),
                "target_hits": sum(m["target_hits"] for m in metrics),
                "target_count": sum(m["target_count"] for m in metrics),
                "term_acc": sum(m["target_hits"] for m in metrics)
                / max(1, sum(m["target_count"] for m in metrics)),
                "term_fa_total": sum(m["term_fa"] for m in metrics),
                "term_fa_per_clip": sum(m["term_fa"] for m in metrics) / max(1, len(group)),
                "wer": sum(m["word_errors"] for m in metrics)
                / max(1, sum(m["reference_words"] for m in metrics)),
                "statuses": dict(Counter(r["status"] for r in group)),
                "false_terms": dict(Counter(t for m in metrics for t in m["false_terms"])),
                "vetoed_terms": dict(Counter(t for r in group for t in r.get("vetoed_terms", []))),
                "recorded_calls": sum(r.get("ledger_request_id") is not None for r in group),
                "cost_usd": sum(r["cost_usd"] for r in group),
                "original_client_latency_median_ms": statistics.median(latency)
                if latency
                else None,
                "original_client_latency_range_ms": [min(latency), max(latency)]
                if latency
                else None,
                "latency_scope": "original fresh successful client calls; ledger/HTTP included; cached ASR excluded; not fresh end-to-end",
                "reused_saved_calls": sum(r.get("reused_saved_call", False) for r in group),
                "abstain_base_outputs": sum(r["hypothesis"] == r["base"] for r in group),
            }
    return entries


def run(split, frozen, output):
    plan = validate_plan(frozen, output)
    freeze = read_json(frozen / "freeze.json")
    if split == "test":
        dev = read_json(output / "dev-report.json")
        if (
            not dev["complete"]
            or dev["plan_sha256"] != digest(output / "plan.json")
            or dev["rows_sha256"] != digest(output / "dev-rows.jsonl")
        ):
            raise ValueError("complete fixed DEV required before TEST")
    path = output / f"{split}-rows.jsonl"
    existing = read_rows(path) if path.exists() else []
    by_key = {(r["model"], r["id"], r["method"]): r for r in existing}
    if len(by_key) != len(existing):
        raise ValueError("duplicate cached row")
    cases = list(requests(split, frozen, freeze))
    expected_keys = {(m, r["id"], r["method"]) for m in MODELS for r, *_ in cases}
    if set(by_key) - expected_keys:
        raise ValueError("unexpected cached row")
    expected_prompts = [
        {"id": r["id"], "method": r["method"], "sha256": object_hash(messages)}
        for r, _, _, messages in cases
    ]
    if expected_prompts != plan["prompt_hashes"][split]:
        raise ValueError("fixed request set changed")
    # Validate every cache entry before making any additional paid call.
    for model in MODELS:
        for r, _, _, messages in cases:
            prior = by_key.get((model, r["id"], r["method"]))
            if prior:
                validate_cached(prior, request_hash(model, messages, plan))
    references = {u.id: u for u in load_manifest(ROOT / "manifest.jsonl", split=split)}
    inventory = read_json(frozen / f"{split}-report.json")["term_inventory"]
    rows, stopped = [], False
    for model in MODELS:
        unavailable = False
        for source, evidence, ctx, messages in cases:
            prior = by_key.get((model, source["id"], source["method"]))
            skip = (
                "budget_stopped_base_fallback"
                if stopped
                else "model_unavailable_base_fallback"
                if unavailable
                else None
            )
            row = infer(
                source, evidence, ctx, messages, model, fixed_limits(freeze), plan, prior, skip
            )
            stopped |= (
                row.get("error") == "BudgetExceeded"
                or row["status"] == "budget_stopped_base_fallback"
            )
            unavailable |= (
                row.get("http_status") in (400, 401, 402, 403, 404, 429)
                or row["status"] == "model_unavailable_base_fallback"
            )
            ref = references[row["id"]]
            row["metrics"] = score_text(
                ref.text, row["hypothesis"], ref.target_terms, inventory
            ).to_dict()
            offered = {c.text for span in evidence.rich.spans for c in span.candidates}
            row["unexpected_terms"] = [
                t
                for t in inventory
                if contains_term(row["hypothesis"], t)
                and not contains_term(row["base"], t)
                and t not in offered
            ]
            row["row_sha256"] = object_hash(
                {k: v for k, v in row.items() if k not in ("row_sha256", "reused_saved_call")}
            )
            rows.append(row)
            # Keep not-yet-visited saved calls during resume/interruption.
            visited = {(r["model"], r["id"], r["method"]) for r in rows}
            durable = rows + [r for key, r in by_key.items() if key not in visited]
            atomic_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in durable))
            atomic_text(
                output / "progress.md",
                f"{split}: {len(rows)}/{len(expected_keys)} scored rows; cost ${sum(r['cost_usd'] for r in rows):.8f}; diagnostic exposed TEST, frozen requests.\n",
            )
            if len(rows) % 10 == 0:
                print(
                    f"{split} {len(rows)}/{len(expected_keys)} ${sum(r['cost_usd'] for r in rows):.6f}",
                    flush=True,
                )
    report = {
        "split": split,
        "complete": len(rows) == len(expected_keys),
        "plan_sha256": digest(output / "plan.json"),
        "rows_sha256": digest(path),
        "summary": summary(rows),
        "term_inventory": inventory,
        "selected_ids": list(dict.fromkeys(r["id"] for r, *_ in cases)),
        "created_at": datetime.now(UTC).isoformat(),
        "budget_stopped": stopped,
        "interpretation": "Diagnostic comparison on previously reviewed TEST examples; not a new blind holdout.",
    }
    write_json(output / f"{split}-report.json", report)
    print(json.dumps(report["summary"], indent=2), flush=True)


def audit(frozen, output):
    plan = validate_plan(frozen, output)
    freeze = read_json(frozen / "freeze.json")
    all_rows = []
    for split in ("dev", "test"):
        report = read_json(output / f"{split}-report.json")
        path = output / f"{split}-rows.jsonl"
        if digest(path) != report["rows_sha256"] or report["plan_sha256"] != digest(
            output / "plan.json"
        ):
            raise ValueError("report provenance changed")
        rows = read_rows(path)
        reference = {u.id: u for u in load_manifest(ROOT / "manifest.jsonl", split=split)}
        cases = {
            (r["id"], r["method"]): (r, ev, ctx, messages)
            for r, ev, ctx, messages in requests(split, frozen, freeze)
        }
        if Counter((r["model"], r["id"], r["method"]) for r in rows) != Counter(
            {(m, i, method): 1 for m in MODELS for i, method in cases}
        ):
            raise ValueError("audit missing/duplicate scored cases")
        for row in rows:
            _, evidence, _, messages = cases[row["id"], row["method"]]
            validate_cached(row, request_hash(row["model"], messages, plan))
            if row["messages"] != messages:
                raise ValueError("audit model prompt changed")
            expected_text = row["base"]
            if row["status"] == "selected":
                # The frozen reconstruction and DEV vetoes already validated the raw schema.
                raw_choices = json.loads(row["raw"])["choices"]
                import re

                choices = []
                for span, choice in zip(evidence.rich.spans, raw_choices, strict=True):
                    if type(choice) is not int or not 0 <= choice < len(span.candidates):
                        raise ValueError("audit invalid candidate index")
                    candidate = span.candidates[choice]
                    pattern = evidence.config.literal_veto_patterns.get(candidate.text)
                    choices.append(
                        0
                        if candidate.term is not None
                        and pattern
                        and re.search(pattern, row["base"], re.IGNORECASE)
                        else choice
                    )
                if row["choices"] != choices:
                    raise ValueError("audit veto decisions changed")
                expected_text = evidence.reconstruct(choices)
            if row["hypothesis"] != expected_text:
                raise ValueError("audit noncandidate edit")
            ref = reference[row["id"]]
            if (
                row["metrics"]
                != score_text(
                    ref.text, expected_text, ref.target_terms, report["term_inventory"]
                ).to_dict()
            ):
                raise ValueError("audit metrics changed")
        if summary(rows) != report["summary"]:
            raise ValueError("audit summary changed")
        all_rows.extend(rows)
    ledger = ledger_rows()
    groups = defaultdict(list)
    for entry in ledger:
        groups[entry["request_id"]].append(entry)
    used = [r["ledger_request_id"] for r in all_rows if r["ledger_request_id"]]
    if len(set(used)) != len(used) or set(used) != set(groups):
        raise ValueError("audit unrecorded or duplicate ledger request")
    for row in all_rows:
        if row["ledger_request_id"]:
            entries = groups[row["ledger_request_id"]]
            if [e["status"] for e in entries] != row["ledger_statuses"] or abs(
                sum(e["cost_usd"] for e in entries) - row["cost_usd"]
            ) > 1e-9:
                raise ValueError("audit ledger attribution changed")
    cost = sum(e["cost_usd"] for e in ledger)
    if cost > CAP or abs(cost - sum(r["cost_usd"] for r in all_rows)) > 1e-9:
        raise ValueError("audit cap/accounting mismatch")
    result = {
        "verified_scored_rows": len(all_rows),
        "tag_cost_usd": cost,
        "ledger_requests": len(groups),
        "settled_requests": sum(e["status"] == "settled" for e in ledger),
        "rejected_requests": sum(e["status"] == "rejected" for e in ledger),
        "unresolved_reservations": sum(len(v) == 1 for v in groups.values()),
        "global_spent_usd": llm.spent_usd(),
        "plan_sha256": digest(output / "plan.json"),
        "frozen_artifacts": plan["frozen_artifacts"],
    }
    write_json(output / "audit.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "dev", "test", "audit"))
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.resolve().drive.upper() != "D:":
        parser.error("all run/cache artifacts must be on D:")
    if llm.OPENROUTER_BUDGET_USD != 20:
        parser.error("shared global cap must remain $20")
    with FileLock(str(LOCKS_DIR / "resolver-models-experiment.lock"), timeout=1):
        if args.stage == "prepare":
            plan = prepare(args.frozen, args.output)
            print(
                json.dumps(
                    {
                        k: plan[k]
                        for k in (
                            "models",
                            "prices_per_token_usd",
                            "rough_token_cost_estimate_usd",
                            "conservative_sum_of_call_reservations_usd",
                        )
                    }
                )
            )
        elif args.stage == "audit":
            audit(args.frozen, args.output)
        else:
            run(args.stage, args.frozen, args.output)


if __name__ == "__main__":
    main()
