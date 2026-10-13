"""Small DEV-only model/schema comparison on saved synthetic ASR, no GPU.

Every paid request goes through llm.chat with one cumulative $3 tag cap. Reuses
frozen candidates and prompts, includes no references/targets in model messages.
Raw prompts and responses are retained only in the D: run directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from datetime import UTC, datetime
from pathlib import Path

import httpx
from filelock import FileLock

from contextvoice import llm
from contextvoice.eval.manifest import load_context, load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.resolve.controls import (
    CHOICE_NOTE,
    LexicalConfig,
    choice_messages,
    lexical_rich,
    resolve_choices,
)
from contextvoice.resolve.resolver import Limits

ROOT = Path("D:/contextvoice-data/datasets/coding-controls")
FROZEN = Path("D:/contextvoice-data/runs/resolver-controls/v3")
OUTPUT = Path("D:/contextvoice-data/runs/s2-models")
MODELS = ("anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "deepseek/deepseek-v4.1-flash")
TAG, CAP = "s2-models", 3.0
METHOD = "context_rich_resolver"


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def prepare(output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((FROZEN / "config.json").read_text())
    report = json.loads((FROZEN / "dev-report.json").read_text())
    limits = replace(Limits(**config["limits"]), tag=TAG, budget_usd=CAP)
    ctx = load_context(ROOT / "contexts/project.json")
    dev_ids = set(report["selected_ids"])
    source = [r for r in read_rows(FROZEN / "dev-rows.jsonl") if r["method"] == METHOD]
    if len(source) != 56 or {r["id"] for r in source} != dev_ids or any(r["split"] != "dev" for r in source):
        raise ValueError("expected frozen DEV56 context-only inventory")
    requests = []
    for row in source:
        evidence = lexical_rich(row["base"], ctx, config=LexicalConfig(**config["lexical"]))
        messages = choice_messages(evidence, ctx, limits)
        if json.loads(messages[1]["content"]) != row["prompt_data"]:
            raise ValueError("frozen candidate inventory changed")
        requests.append((row, evidence, messages))
    return ctx, limits, requests


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"]].append(row)
    summary = {}
    for model, group in groups.items():
        hits, count, fa, errors, words = (sum(r["metrics"][k] for r in group) for k in
            ("target_hits", "target_count", "term_fa", "word_errors", "reference_words"))
        latency = sorted(r["latency_ms"] for r in group if r.get("latency_ms") is not None)
        summary[model] = {"rows": len(group), "target_hits": hits, "target_count": count,
            "term_acc": hits / count if count else None, "term_fa_total": fa,
            "word_errors": errors, "reference_words": words, "wer": errors / words,
            "statuses": dict(Counter(r.get("status", "baseline") for r in group)),
            "latency_ms_p50": statistics.median(latency) if latency else None,
            "latency_ms_p95": latency[min(len(latency)-1, int((len(latency)-1)*.95+.5))] if latency else None,
            "latency_n": len(latency), "cost_usd": sum(r.get("cost_usd", 0) for r in group),
            "measurement": group[0].get("measurement", "fresh resolver client call, saved ASR")}
    return summary


def run(output=OUTPUT, models=MODELS, limit=None, structured=True):
    ctx, limits, requests = prepare(output)
    if limit:
        requests = requests[:limit]
    ids = {row["id"] for row, _, _ in requests}
    dataset = {u.id: u for u in load_manifest(ROOT / "manifest.jsonl", split="dev") if u.context_id == "project"}
    inventory = json.loads((FROZEN / "dev-report.json").read_text())["term_inventory"]
    baseline = []
    # Saved old-model results, not new old-model calls or present-day latency.
    for path, model_label in ((FROZEN / "dev-rows.jsonl", "historical/openai/gpt-4.1-mini"),
                            (Path("D:/contextvoice-data/runs/resolver-models/dev-rows.jsonl"), None)):
        for r in read_rows(path):
            if r["method"] == METHOD and r["id"] in ids:
                baseline.append({**r, "model": model_label or "historical/" + r["model"],
                                 "measurement": "saved sprint-1 resolver output and original client latency"})
    for row, _, _ in requests:
        u = dataset[row["id"]]
        baseline.append({"id": row["id"], "model": "saved/base_unhinted",
                         "measurement": "saved ASR text; latency not measured",
                         "metrics": score_text(u.text, row["base"], u.target_terms, inventory).to_dict()})
    plan = {"created_at": datetime.now(UTC).isoformat(), "split": "dev", "ids": sorted(ids),
            "method": METHOD, "models": list(models), "tag": TAG, "cap_usd": CAP,
            "limits": asdict(limits), "structured": structured,
            "prompt_hashes": {r["id"]: object_hash(m) for r, _, m in requests},
            "prices_per_token_usd": {m: llm._pricing(m) for m in models},
            "pricing_checked_at": datetime.now(UTC).isoformat(),
            "system_prompt_sha256": hashlib.sha256(CHOICE_NOTE.encode()).hexdigest(),
            "scope": "Frozen clean synthetic controls DEV56, context-only lexical slots; no TEST tuning, no audio inference"}
    plan_path = output / "plan.json"
    prior_plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    if prior_plan and any(prior_plan[k] != plan[k] for k in ("ids", "models", "prompt_hashes", "structured", "limits")):
        raise ValueError("output already contains a different plan; use a fresh D: directory")
    if not prior_plan:
        write_json(plan_path, plan)
    path = output / "rows.jsonl"
    fresh = read_rows(path) if path.exists() else []
    for record in fresh:
        u = dataset[record["id"]]
        record["metrics"] = score_text(u.text, record["text"], u.target_terms, inventory).to_dict()
    existing = {(r["id"], r["model"]): r for r in fresh}
    if len(existing) != len(fresh):
        raise ValueError("duplicate cached rows")
    stop = False
    for model in models:
        metadata = llm._model_metadata(model)
        temperature = 0 if "temperature" in metadata.get("supported_parameters", []) else None
        for row, evidence, messages in requests:
            if (row["id"], model) in existing:
                continue
            u = dataset[row["id"]]
            record = {"id": row["id"], "model": model, "split": "dev", "method": METHOD,
                      "base": row["base"], "messages": messages, "prompt_sha256": object_hash(messages)}
            try:
                out = resolve_choices(evidence, ctx, model, limits=limits, structured=structured,
                                      reasoning={"enabled": False, "exclude": True}, temperature=temperature)
                record.update(asdict(out))
            except (llm.BudgetExceeded, httpx.HTTPError, RuntimeError, ValueError) as exc:
                # Store type only: provider exception text may include private input.
                record.update(text=row["base"], status="error_base_fallback", error=type(exc).__name__,
                              latency_ms=None, cost_usd=0)
                if isinstance(exc, llm.BudgetExceeded):
                    stop = True
            record["metrics"] = score_text(u.text, record["text"], u.target_terms, inventory).to_dict()
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
            fresh.append(record)
            print(f"{model} {len([r for r in fresh if r['model']==model])}/{len(requests)} {record['status']}", flush=True)
            report = {"updated_at": datetime.now(UTC).isoformat(), "expected_fresh_rows": len(requests)*len(models),
                      "completed_fresh_rows": len(fresh), "complete": len(fresh)==len(requests)*len(models),
                      "summary": summarize([*baseline, *fresh]), "global_spent_usd": llm.spent_usd()}
            with llm._LEDGER_LOCK:
                report["tag_spent_usd_including_reservations"] = llm._spent_unlocked(TAG)
            write_json(output / "summary.json", report)
            if stop:
                break
        if stop:
            break
    # Recompute scoring on the same frozen 16-term inventory, including resumes;
    # this does not regenerate model responses or their timing/accounting.
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in fresh), encoding="utf-8")
    report = {"updated_at": datetime.now(UTC).isoformat(), "expected_fresh_rows": len(requests)*len(models),
              "completed_fresh_rows": len(fresh), "complete": len(fresh)==len(requests)*len(models),
              "term_inventory": inventory, "summary": summarize([*baseline, *fresh]),
              "global_spent_usd": llm.spent_usd()}
    with llm._LEDGER_LOCK:
        report["tag_spent_usd_including_reservations"] = llm._spent_unlocked(TAG)
    write_json(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--json-mode", action="store_true", help="Use legacy JSON object request for a separate schema diagnostic")
    args = parser.parse_args()
    if args.output.resolve().drive.upper() != "D:":
        parser.error("run artifacts must stay on D:")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "run.lock"), timeout=0):
        run(args.output, tuple(args.models), args.limit, not args.json_mode)
