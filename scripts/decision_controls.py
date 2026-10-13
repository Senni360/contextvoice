"""Fit empirical candidate-score calibration and tune on disjoint DEV families.

CPU-only replay of existing unhinted tiny.en outputs. No ASR, LLM or GPU calls.
TEST labels/hypotheses never enter fitting, selection or the reported cohort.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path

from contextvoice.decision import (
    Decider,
    DecisionContext,
    EmpiricalCalibration,
    ScoreBackend,
    Thresholds,
)
from contextvoice.decision.policy import offered
from contextvoice.eval.metrics import contains_term, score_text
from contextvoice.resolve.controls import lexical_rich
from contextvoice.types import ContextBundle, Term

EDGES = (0.0, 0.75, 0.90, 0.98, 1.0)
GRID = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90, 0.98, 1.0)


def read_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def load_records(dataset: Path, predictions: Path):
    manifest = {
        r["id"]: r
        for r in read_jsonl(dataset / "manifest.project.jsonl")
        if r["split"] == "dev" and r["id"].endswith("-clean")
    }
    metadata = {r["id"]: r for r in read_jsonl(dataset / "metadata.jsonl") if r["id"] in manifest}
    ctx = ContextBundle(
        **{
            **(value := json.loads((dataset / "contexts/project.json").read_text())),
            "terms": [Term(**term) for term in value["terms"]],
        }
    )
    inventory = set()
    for path in sorted((dataset / "contexts").glob("*.json")):
        inventory.update(t["text"] for t in json.loads(path.read_text())["terms"])
    saved = {}
    hinted = {}
    for row in read_jsonl(predictions):
        if row["id"] not in manifest:
            continue
        if row["ablation"] == "none":
            if row["id"] in saved:
                raise ValueError("duplicate DEV prediction")
            saved[row["id"]] = row["hypothesis"]
        elif row["ablation"] == "project":
            hinted[row["id"]] = row["hypothesis"]
    if saved.keys() != manifest.keys() or hinted.keys() != manifest.keys():
        raise ValueError("complete clean DEV unhinted/project predictions required")
    records = []
    for key, item in sorted(manifest.items()):
        evidence = lexical_rich(saved[key], ctx)
        # Only canonical context terms are replacement proposals; ordinary spoken
        # forms are not term-recovery targets and must not compete as identical aliases.
        for span in evidence.rich.spans:
            span.candidates = [c for c in span.candidates if c.term is not None]
        records.append(
            {
                "id": key,
                "family": metadata[key]["family"],
                "manifest": item,
                "base": saved[key],
                "hinted": hinted[key],
                "evidence": evidence,
            }
        )
    return records, ctx, sorted(inventory)


def fit_calibration(records, ctx, dataset):
    observations = [[] for _ in EDGES[:-1]]
    backend = ScoreBackend()
    for row in records:
        for span in row["evidence"].rich.spans:
            options = offered(span, None)
            proposal = backend.propose(span, options, DecisionContext(ctx, row["base"]))
            if proposal.index == 0:
                continue
            # Binary correctness of the proposed context replacement, not correctness
            # of heard and not a normalized distribution across all options.
            correct = contains_term(row["manifest"]["text"], options[proposal.index].text)
            for i, (lower, upper) in enumerate(pairwise(EDGES)):
                if lower <= proposal.score < upper or (
                    i == len(observations) - 1 and proposal.score == upper
                ):
                    observations[i].append(int(correct))
                    break
    bins = [
        {"lower": lower, "upper": upper, "correct": sum(values), "count": len(values)}
        for lower, upper, values in zip(EDGES, EDGES[1:], observations)
        if values
    ]
    return {
        "schema": 1,
        "method": "empirical_bins",
        "backend_id": backend.backend_id,
        "source": {
            "dataset": str(dataset),
            "split": "dev",
            "groups": sorted({r["family"] for r in records}),
            "label": "selected context replacement literally present in reference",
            "scope": "synthetic clean tiny.en, not transferable human calibration",
        },
        "bins": bins,
    }


def replay(records, ctx, inventory, decider=None, *, variant="base"):
    rows = []
    for row in records:
        decisions = []
        text = row[variant] if decider is None else row["base"]
        if decider is not None:
            for span in row["evidence"].rich.spans:
                decisions.append(decider.decide(span, ctx=DecisionContext(ctx, row["base"])))
            for (start, end), result in reversed(list(zip(row["evidence"].ranges, decisions))):
                text = text[:start] + result.choice + text[end:]
        metrics = score_text(
            row["manifest"]["text"], text, row["manifest"]["target_terms"], inventory
        )
        rows.append(
            {
                "metrics": metrics,
                "negative": not row["manifest"]["target_terms"],
                "actions": [d.action for d in decisions],
                "text": text,
            }
        )
    targets = sum(r["metrics"].target_count for r in rows)
    hits = sum(r["metrics"].target_hits for r in rows)
    false = sum(r["metrics"].term_fa for r in rows)
    negative = [r for r in rows if r["negative"]]
    errors = sum(r["metrics"].word_errors for r in rows)
    words = sum(r["metrics"].reference_words for r in rows)
    return {
        "utterances": len(rows),
        "target_hits": hits,
        "target_count": targets,
        "term_acc": hits / targets if targets else None,
        "false_terms": false,
        "term_fa_per_utterance": false / len(rows),
        "negative_utterances": len(negative),
        "negative_inserted_utterances": sum(r["metrics"].term_fa > 0 for r in negative),
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / words,
        "substituted_spans": sum(r["actions"].count("substitute") for r in rows),
        "asked_spans": sum(r["actions"].count("ask") for r in rows),
    }


def run(dataset: Path, predictions: Path, output: Path):
    records, ctx, inventory = load_records(dataset, predictions)
    families = sorted({r["family"] for r in records})
    if len(families) < 4:
        raise ValueError("need at least four independent DEV families")
    # Stratify authored DEV family categories so both fitting and tuning include
    # positives/negatives. No prediction correctness participates in this split.
    positive_families = sorted({r["family"] for r in records if r["manifest"]["target_terms"]})
    negative_families = sorted(set(families) - set(positive_families))
    if len(positive_families) < 2 or len(negative_families) < 2:
        raise ValueError("need two positive and two negative DEV families")
    fit_families = set(positive_families[::2] + negative_families[::2])
    fit = [r for r in records if r["family"] in fit_families]
    tune = [r for r in records if r["family"] not in fit_families]
    value = fit_calibration(fit, ctx, dataset)
    calibration = EmpiricalCalibration.from_dict(value)
    trials = []
    for threshold in GRID:
        policy = Thresholds(substitute_p=threshold, ask_p=min(0.2, threshold))
        summary = replay(
            tune,
            ctx,
            inventory,
            Decider(ScoreBackend(), thresholds=policy, calibration=calibration),
        )
        trials.append({"thresholds": asdict(policy), "summary": summary})
    # Explicit disabled automatic-substitution control guarantees a safe fallback.
    disabled = Thresholds(auto_substitute=False)
    trials.append(
        {
            "thresholds": asdict(disabled),
            "summary": replay(
                tune,
                ctx,
                inventory,
                Decider(ScoreBackend(), thresholds=disabled, calibration=calibration),
            ),
        }
    )
    acceptable = [t for t in trials if t["summary"]["false_terms"] == 0]
    if not acceptable:
        selected = trials[-1]  # inherited false terms cannot be fixed by abstaining
    else:
        selected = min(
            acceptable,
            key=lambda t: (
                -t["summary"]["target_hits"],
                t["summary"]["word_errors"],
                t["summary"]["substituted_spans"],
                t["thresholds"]["auto_substitute"],
            ),
        )
    policy = Thresholds(**selected["thresholds"])
    report = {
        "scope": "DEV-only CPU replay of existing synthetic tiny.en ASR; no new inference",
        "probability_warning": "empirical fit sample is small; no human/general calibration claim",
        "calibration_families": sorted(fit_families),
        "tuning_families": sorted(set(families) - fit_families),
        "calibration_utterances": len(fit),
        "tuning_utterances": len(tune),
        "inventory": inventory,
        "selected": selected,
        "trials": trials,
        "full_dev": {
            "unhinted": replay(records, ctx, inventory),
            "project_hinted": replay(records, ctx, inventory, variant="hinted"),
            "decision": replay(
                records,
                ctx,
                inventory,
                Decider(ScoreBackend(), thresholds=policy, calibration=calibration),
            ),
        },
        "inputs_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (dataset / "manifest.project.jsonl", dataset / "metadata.jsonl", predictions)
        },
        "spend_usd": 0,
        "gpu_used": False,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("calibration.json", value),
        ("thresholds.json", asdict(policy)),
        ("controls-dev.json", report),
    ):
        (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "full_dev": report["full_dev"]}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path("D:/contextvoice-data/datasets/coding-controls")
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("D:/contextvoice-data/runs/data-controls/whisper-tiny-cpu/predictions.jsonl"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("D:/contextvoice-data/runs/s2-decision")
    )
    args = parser.parse_args()
    run(args.dataset, args.predictions, args.output)


if __name__ == "__main__":
    main()
