"""Offline, preregistered framing compatibility diagnostic; no paid transport."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from resolve_model_audit import replay_row
from resolve_model_compare import (
    FROZEN,
    METHODS,
    REPO,
    ROOT,
    digest,
    fixed_limits,
    object_hash,
    read_json,
    read_rows,
    request_hash,
    requests,
    source_digest,
    validate_cached,
    validate_plan,
    verify_frozen,
)
from resolve_model_compare import (
    OUTPUT as CACHE,
)

from contextvoice import llm
from contextvoice.data.controls import atomic_text, write_json
from contextvoice.eval.manifest import load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.resolve.controls import resolve_choices

OUTPUT = Path("D:/contextvoice-data/runs/resolver-compat")
SONNET = "anthropic/claude-sonnet-4.5"
VERSION = "unique-terminal-json-v1"
NEGATION = re.compile(r"\b(?:no|not|never|neither|nor|without)\b|\b\w+n['’]t\b", re.IGNORECASE)


class FrameError(ValueError):
    """The raw response cannot be normalized unambiguously."""


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise FrameError("duplicate_key")
        result[key] = value
    return result


def reject_constant(value):
    raise FrameError("nonfinite_json")


def normalize_frame(raw, evidence, limits):
    """Extract syntax only: one terminal JSON object, optionally fenced.

    Prefix prose never supplies choices. Any other braces or fences make the
    frame ambiguous. A JSON object must start on its own line. Trailing prose,
    incomplete fences/JSON, extra keys, duplicate keys and guessed choices fail.
    """
    if len(raw) > limits.output_chars * 6 + 128:
        raise FrameError("response_bound")
    text = raw.strip()
    if not text:
        raise FrameError("empty_response")
    kind = "whole_json"
    if "```" in text:
        match = re.fullmatch(
            r"(?P<prefix>[\s\S]*?)(?:^|\n)```(?:json)?[ \t]*\r?\n"
            r"(?P<body>[\s\S]*?)\r?\n```", text
        )
        if not match or "```" in match["prefix"] or "```" in match["body"]:
            raise FrameError("ambiguous_or_incomplete_fence")
        prefix, body = match["prefix"], match["body"].strip()
        kind = "prose_fenced_json" if prefix.strip() else "fenced_json"
    elif text.startswith("{"):
        prefix, body = "", text
    else:
        match = re.search(r"(?:^|\n)(?P<body>\{[\s\S]*)$", text)
        if not match:
            raise FrameError("no_terminal_object")
        prefix, body = text[:match.start()], match["body"]
        kind = "prose_terminal_json"
    if "{" in prefix or "}" in prefix:
        raise FrameError("ambiguous_prefix_object")
    try:
        data = json.loads(body, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
    except FrameError:
        raise
    except (ValueError, RecursionError):
        raise FrameError("incomplete_or_invalid_json") from None
    if not isinstance(data, dict) or set(data) != {"choices"}:
        raise FrameError("schema_keys")
    choices = data["choices"]
    if not isinstance(choices, list) or len(choices) != len(evidence.rich.spans):
        raise FrameError("slot_cardinality")
    if any(type(c) is not int or not 0 <= c < len(s.candidates)
           for c, s in zip(choices, evidence.rich.spans, strict=True)):
        raise FrameError("choice_index")
    return json.dumps(data, separators=(",", ":")), kind


def cached_call(row, raw):
    return llm.ChatResult(raw, row["returned_model"], row["cost_usd"],
                          row["latency_ms"], row["usage"])


def compatibility(row, evidence, ctx, limits):
    """Pass normalized JSON through the original validator, vetoes and ranges."""
    base = evidence.rich.base.text
    fallback = {"text": base, "status": "compat_base_fallback", "choices": [],
                "guarded_choices": 0, "vetoed_terms": []}
    if not base.strip() or not evidence.rich.spans:
        return {**fallback, "status": "no_choices_no_call", "frame": "no_call"}
    cursor = 0
    for (start, end), span in zip(evidence.ranges, evidence.rich.spans, strict=True):
        if not 0 <= cursor <= start < end <= len(base) or base[start:end] != span.heard:
            raise ValueError("invalid frozen range")
        cursor = end
    try:
        normalized, frame = normalize_frame(row["raw"], evidence, limits)
    except FrameError as exc:
        return {**fallback, "frame": str(exc)}
    with patch.object(llm, "chat", return_value=cached_call(row, normalized)) as mocked:
        result = resolve_choices(evidence, ctx, row["model"], limits=limits)
    if mocked.call_count != 1:
        raise ValueError("expected one cached call")
    if result.status != "selected":
        return {**fallback, "frame": "frozen_validator_rejection"}
    if NEGATION.findall(result.text) != NEGATION.findall(base):
        return {**fallback, "frame": "negation_change"}
    # Independently check byte-preserved gaps and exact offered replacements.
    pieces, cursor = [], 0
    for (start, end), span, choice in zip(
        evidence.ranges, evidence.rich.spans, result.choices, strict=True
    ):
        if not 0 <= cursor <= start < end <= len(base) or base[start:end] != span.heard:
            raise ValueError("invalid frozen range")
        pieces.extend((base[cursor:start], span.candidates[choice].text))
        cursor = end
    pieces.append(base[cursor:])
    if "".join(pieces) != result.text:
        raise ValueError("gap or candidate changed")
    return {k: getattr(result, k) for k in fallback} | {"frame": frame}


def summarize(rows):
    result = {}
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        scores = [r["metrics"] for r in group]
        negative = [s for s in scores if s["target_count"] == 0]
        result[method] = {
            "clips": len(group), "target_hits": sum(s["target_hits"] for s in scores),
            "target_count": sum(s["target_count"] for s in scores),
            "negative_clips": len(negative),
            "negative_insertion_clips": sum(s["term_fa"] > 0 for s in negative),
            "term_fa_total": sum(s["term_fa"] for s in scores),
            "word_errors": sum(s["word_errors"] for s in scores),
            "reference_words": sum(s["reference_words"] for s in scores),
            "wer": sum(s["word_errors"] for s in scores)
            / max(1, sum(s["reference_words"] for s in scores)),
            "frames": dict(Counter(r["frame"] for r in group)),
            "statuses": dict(Counter(r["status"] for r in group)),
            "changed_vs_frozen_outputs": sum(r["text"] != r["frozen_text"] for r in group),
            "vetoed_terms": dict(Counter(t for r in group for t in r["vetoed_terms"])),
        }
    return result


def inputs():
    paths = [CACHE / "plan.json", *[CACHE / f"{split}-{name}" for split in ("dev", "test")
                                  for name in ("rows.jsonl", "report.json")],
             ROOT / "manifest.jsonl", FROZEN / "freeze.json"]
    return {str(p): digest(p) for p in paths}


def sources():
    paths = [Path(__file__), REPO / "scripts/resolve_model_compare.py",
             REPO / "scripts/resolve_model_audit.py"]
    return {p.name: source_digest(p) for p in paths}


def replay(split, output):
    original_plan = validate_plan(FROZEN, CACHE)
    freeze, _ = verify_frozen(FROZEN)
    limits = fixed_limits(freeze)
    # No production call can escape the nested saved-response mocks.
    with patch.object(llm, "chat", side_effect=AssertionError("offline transport forbidden")):
        cases = {(r["id"], r["method"]): (e, c, m)
                 for r, e, c, m in requests(split, FROZEN, freeze)}
        rows = read_rows(CACHE / f"{split}-rows.jsonl")
        expected = {(model, identifier, method) for model in original_plan["models"]
                    for identifier, method in cases}
        if len(rows) != len(expected) or {(r["model"], r["id"], r["method"])
                                          for r in rows} != expected:
            raise ValueError("missing or duplicate cache row")
        refs = {u.id: u for u in load_manifest(ROOT / "manifest.jsonl", split=split)}
        inventory = read_json(FROZEN / f"{split}-report.json")["term_inventory"]
        adapted, frames, audit_count = [], [], 0
        for row in rows:
            evidence, ctx, messages = cases[row["id"], row["method"]]
            validate_cached(row, request_hash(row["model"], messages, original_plan))
            if row["messages"] != messages or json.loads(messages[1]["content"]) != row["prompt_data"]:
                raise ValueError("cached prompt changed")
            replay_row(row, evidence, ctx, limits)
            ref = refs[row["id"]]
            score = score_text(ref.text, row["hypothesis"], ref.target_terms, inventory).to_dict()
            if score != row["metrics"]:
                raise ValueError("frozen metrics changed")
            audit_count += 1
            if row["model"] != SONNET:
                continue
            result = compatibility(row, evidence, ctx, limits)
            score = score_text(ref.text, result["text"], ref.target_terms, inventory).to_dict()
            adapted.append({"id": row["id"], "method": row["method"], **result,
                            "frozen_text": row["hypothesis"], "metrics": score,
                            "source_row_sha256": row["row_sha256"],
                            "request_sha256": row["request_sha256"],
                            "raw_sha256": object_hash(row["raw"]),
                            "new_cost_usd": 0, "original_cost_usd": row["cost_usd"],
                            "original_latency_ms": row["latency_ms"],
                            "ledger_request_id": row["ledger_request_id"]})
            frames.append({"id": row["id"], "method": row["method"],
                           "frozen_status": row["status"], "frame": result["frame"],
                           "completion_tokens": row["usage"].get("completion_tokens"),
                           "at_output_cap": row["usage"].get("completion_tokens") == 256,
                           "reasoning_tokens": row["usage"].get("completion_tokens_details", {}).get("reasoning_tokens"),
                           "raw_sha256": object_hash(row["raw"])})
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{split}-compat-rows.jsonl"
    atomic_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in adapted))
    write_json(output / f"{split}-frames.json", frames)
    report = {"kind": "exposed-data-offline-framing-diagnostic", "split": split,
              "recorded_at": datetime.now(UTC).isoformat(), "version": VERSION,
              "offline_original_replays": audit_count,
              "new_calls": 0, "new_cost_usd": 0, "summary": summarize(adapted),
              "rows_sha256": digest(path), "frames_sha256": digest(output / f"{split}-frames.json"),
              "at_output_cap": sum(f["at_output_cap"] for f in frames),
              "cap_without_accepted_frame": sum(f["at_output_cap"] and r["status"] == "compat_base_fallback"
                                                for f, r in zip(frames, adapted, strict=True)),
              "envelope_limit": "Cache retains content/usage, not HTTP response envelope, provider identity or finish_reason."}
    write_json(output / f"{split}-compat-report.json", report)
    return report


def prepare(output):
    path = output / "repair-plan.json"
    if path.exists():
        return validate_repair(output)
    dev = replay("dev", output)
    plan = {"kind": "DEV-derived-protocol-before-exposed-TEST-replay",
            "prepared_at": datetime.now(UTC).isoformat(), "version": VERSION,
            "dev_summary": dev["summary"], "dev_report_sha256": digest(output / "dev-compat-report.json"),
            "inputs": inputs(), "sources": sources(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "rules": ["One complete terminal choices JSON object; optional json/bare fence and prose prefix.",
                      "Reject competing braces/fences, trailing prose, partial JSON, duplicate/extra keys.",
                      "Exact slot cardinality, integer type and offered index bounds; no prose/string mapping.",
                      "Original validator, output bounds, vetoes and frozen ranges; byte-preserved gaps.",
                      "Negation-token sequence must be unchanged; no new candidate or canonical choice.",
                      "No TEST-dependent tuning; frozen originals retained; exposed TEST is diagnostic only.",
                      "Offline only; zero additional calls, no inferred finish_reason or fresh latency."]}
    write_json(path, plan)
    return plan


def validate_repair(output):
    plan = read_json(output / "repair-plan.json")
    if plan["version"] != VERSION or plan["inputs"] != inputs() or plan["sources"] != sources():
        raise ValueError("repair protocol/cache/source changed")
    if plan["dev_report_sha256"] != digest(output / "dev-compat-report.json"):
        raise ValueError("preregistered DEV report changed")
    return plan


def historical_checks():
    """Evidence for the authorized historical correction; no original row edits."""
    rows = read_rows(FROZEN / "test-rows.jsonl")
    refs = {u.id: u for u in load_manifest(ROOT / "manifest.jsonl", split="test")}
    positives = [r for r in rows if r["method"] in METHODS and refs[r["id"]].target_terms]
    coverage = []
    for row in positives:
        options = [o["text"] for s in row["prompt_data"]["slots"] for o in s["options"]]
        coverage.append({"id": row["id"], "method": row["method"],
                         "all_targets_offered": all(t in options for t in refs[row["id"]].target_terms)})
    auth = [{k: r[k] for k in ("id", "method", "base", "hypothesis", "choices", "prompt_data")}
            for r in positives if r["family"] == "auth-component" and "off" in r["base"]]
    use_state = [{k: r[k] for k in ("id", "method", "base", "hypothesis", "choices", "metrics")}
                 for r in positives if "U-State" in r["base"]]
    if len(coverage) != 30 or not all(r["all_targets_offered"] for r in coverage):
        raise ValueError("historical target-coverage claim mismatch")
    return {"positive_inventories": coverage, "auth_failed_rows": auth, "prefix_useState_rows": use_state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "test", "verify"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.resolve().drive.casefold() != "d:":
        parser.error("run/cache artifacts must be on D:")
    if args.stage == "prepare":
        plan = prepare(args.output)
        print(json.dumps({"prepared_at": plan["prepared_at"], "version": VERSION,
                          "dev_summary": plan["dev_summary"]}, indent=2))
    else:
        plan = validate_repair(args.output)
        if args.stage == "test":
            if (args.output / "test-compat-report.json").exists():
                raise ValueError("TEST diagnostic already exists; use verify")
            report = replay("test", args.output)
            if datetime.fromisoformat(plan["prepared_at"]) >= datetime.fromisoformat(report["recorded_at"]):
                raise ValueError("TEST preceded preregistration")
            write_json(args.output / "historical-checks.json", historical_checks())
            print(json.dumps(report, indent=2))
        else:
            # Replay to a separate directory; preserve preregistered original reports.
            for split in ("dev", "test"):
                prior = read_json(args.output / f"{split}-compat-report.json")
                report = replay(split, args.output / "offline-verification")
                if {k: v for k, v in report.items() if k != "recorded_at"} != {
                    k: v for k, v in prior.items() if k != "recorded_at"
                }:
                    raise ValueError("diagnostic replay changed")
            if historical_checks() != read_json(args.output / "historical-checks.json"):
                raise ValueError("historical checks changed")
            print("500 original response replays + 250 Sonnet compatibility rows verified; zero calls.")


if __name__ == "__main__":
    main()
