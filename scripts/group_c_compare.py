"""Re-score public one-shot TEST against saved sprint-2 Sol on identical clips."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from contextvoice.eval.metrics import contains_term, score_text

ROOT = Path("D:/contextvoice-data/sprint3-groups/C")
PUBLIC = Path("D:/contextvoice-data/datasets")
OLD = Path("D:/contextvoice-data/runs/s2-x-wildcard")


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def keyed(rows):
    result = {}
    for row in rows:
        if row["id"] in result:
            raise ValueError("Duplicate source/result identifier")
        result[row["id"]] = row
    return result


def latency(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return {"n": 0, "p50_ms": None, "p95_ms": None}
    if not all(np.isfinite(v) and v >= 0 for v in values):
        raise ValueError("Invalid timing")
    return {"n": len(values), "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95))}


def compare(items, candidate, baseline, inventories):
    expected = {item["id"] for item in items}
    if set(candidate) != expected or not expected <= set(baseline):
        raise ValueError("Candidate must cover the exact frozen evaluation cohort")
    counts = {name: {"target_hits": 0, "target_count": 0, "term_fa": 0,
                     "word_errors": 0, "reference_words": 0}
              for name in ("candidate", "historical_sol")}
    gains = losses = failures = 0
    valid_times, attempt_times, old_times = [], [], []
    for item in items:
        ident = item["id"]
        row, old = candidate[ident], baseline[ident]
        valid = row.get("status") == "ok"
        # A pure one-shot failure has no ASR fallback to credit.
        text = row.get("text", "") if valid else ""
        if not isinstance(text, str):
            raise TypeError("Candidate output must be text")
        failures += not valid
        timer = row.get("client_latency_ms", row.get("latency_ms",
                        row.get("timings_ms", {}).get("stop_to_parsed")))
        attempt_times.append(timer)
        if valid:
            valid_times.append(timer)
        old_times.append(old.get("latency_ms"))
        for name, hypothesis in (("candidate", text), ("historical_sol", old["text"])):
            metrics = score_text(item["text"], hypothesis, item["target_terms"],
                                 inventories[ident]).to_dict()
            for field in counts[name]:
                counts[name][field] += metrics[field]
        for term in dict.fromkeys(item["target_terms"]):
            before, after = contains_term(old["text"], term), contains_term(text, term)
            gains += after and not before
            losses += before and not after
    for result in counts.values():
        result["term_acc"] = (result["target_hits"] / result["target_count"]
                              if result["target_count"] else None)
        result["wer"] = result["word_errors"] / max(1, result["reference_words"])
    return {"clips": len(items), "candidate_failures": failures,
            "paired_target_gains": gains, "paired_target_losses": losses, **counts,
            "candidate_valid_client_latency": latency(valid_times),
            "candidate_all_attempt_latency": latency(attempt_times),
            "historical_sol_text_stage_latency": latency(old_times)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("fresh", "balanced"), required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(ROOT.resolve()):
        parser.error("Output must stay under Group C data storage")
    try:
        dataset = PUBLIC / ("s2-hard-human-fresh-performance-v1" if args.dataset == "fresh"
                            else "s2-hard-human-balanced-technical-v1")
        raw = keyed(read(dataset / "hypotheses.jsonl"))
        technical = {r["id"] for r in read(dataset / "technical-lexical-manifest.jsonl")}
        items = [r for r in read(dataset / "manifest.jsonl") if r["split"] == "test"
                 and (r["id"] in technical or raw[r["id"]]["cohort"] == "negative_control")]
        inventory = {r["id"]: r["context_terms"] for r in read(dataset / "fa-inventory.jsonl")}
        old_path = (OLD / "round2/fresh-frozen-sol/rows.jsonl" if args.dataset == "fresh"
                    else OLD / "test-single-v2.jsonl")
        candidate, baseline = keyed(read(args.predictions)), keyed(read(old_path))
        report = {"dataset": args.dataset, "split": "test",
                  "scope": "Identical public clips; publisher captions, not listened gold. Historical Sol text-stage latency excludes ASR and is not paired contemporary pipeline latency.",
                  "failure_policy": "No valid one-shot output: empty hypothesis, no saved-ASR credit",
                  "all": compare(items, candidate, baseline, inventory)}
        for cohort in ("lexical", "negative_control"):
            selected = [item for item in items if raw[item["id"]]["cohort"] == cohort]
            report[cohort] = compare(selected, {r["id"]: candidate[r["id"]] for r in selected},
                                     baseline, inventory)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
        print(json.dumps({"comparison_failed": type(error).__name__}))
        return 2
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
