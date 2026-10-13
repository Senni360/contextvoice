"""Fit/replay the CPU decision model on saved ASR; never loads audio or an LLM."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from contextvoice.training import DecisionModel
from contextvoice.training.data import evaluate_text, load_utterances, make_examples, partition_dev
from contextvoice.training.fit import fit_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--backend")
    parser.add_argument("--split", help="Score one preserved manifest split (evaluation only)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--evaluate-model", type=Path, help="Evaluation only; may read heldout splits"
    )
    args = parser.parse_args()
    if args.split and not args.evaluate_model:
        parser.error("--split is evaluation-only; fitting always uses development rows")
    start = time.perf_counter()
    utterances, inputs = load_utterances(
        args.predictions,
        args.dataset,
        backend=args.backend,
        dev_only=args.evaluate_model is None,
        split=args.split,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    if args.evaluate_model:
        model = DecisionModel.load(args.evaluate_model)
        report = {
            "scope": "evaluation only; no weights or thresholds changed",
            "inputs": inputs,
            "text_metrics": evaluate_text(utterances, model),
            "splits": sorted({u.row["split"] for u in utterances}),
            "model": str(args.evaluate_model),
            "model_sha256": hashlib.sha256(args.evaluate_model.read_bytes()).hexdigest(),
        }
    else:
        partitions, split_report = partition_dev(utterances)
        examples = {role: make_examples(rows) for role, rows in partitions.items()}
        model, report = fit_model(
            examples["train"], examples["calibration"], examples["validation"]
        )
        report.update(
            {
                "inputs": inputs,
                "split": split_report,
                "scope": "synthetic DEV prototype; not human/heldout product evidence",
                "text_metrics": {
                    role: evaluate_text(rows, model) for role, rows in partitions.items()
                },
            }
        )
        model.metadata["inputs"] = inputs
        model.metadata["split"] = split_report
        model.save(args.output / "model.json")
    report["wall_seconds"] = time.perf_counter() - start
    report["resources"] = {"llm_spend_usd": 0, "gpu_used": False, "new_dependencies": []}
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "report": str(args.output / "report.json"),
                "wall_seconds": report["wall_seconds"],
                "threshold": model.threshold,
            }
        )
    )


if __name__ == "__main__":
    main()
