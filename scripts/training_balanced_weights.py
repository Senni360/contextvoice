"""Weights-only DEV diagnostic; preserve the primary frozen support gate."""
from __future__ import annotations

import argparse
import hashlib
import json
import runpy
from datetime import UTC, datetime
from pathlib import Path

from contextvoice.training.data import make_examples
from contextvoice.training.fit import fit_model
from contextvoice.training.hard_real import load_hard_rows, partition_connected, replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Frozen primary DEV inputs")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    freeze = json.loads((args.run / "FREEZE.json").read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[1]
    for name, expected in freeze["code_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"primary frozen code changed: {name}")
    api = runpy.run_path(str(root / "scripts/training_hard_real.py"))
    builder = api["proposal_builder"](freeze["proposals"], freeze["generator_freeze"])
    rows, loaded = load_hard_rows(freeze["inputs"], split="dev")
    api["check_publication"](rows, freeze["publication"])
    partitions, split = partition_connected(rows)
    examples = {role: make_examples(group, proposal_builder=builder) for role, group in partitions.items()}
    model, fit = fit_model(examples["train"], examples["calibration"], examples["validation"])
    # This ablation estimates weights/probabilities, never relaxes the policy gate.
    model.threshold = 1.000001
    primary = json.loads((args.run / "model.json").read_text(encoding="utf-8"))
    model.metadata.update(inputs=freeze["inputs"], dev_identities=primary["metadata"]["dev_identities"],
                          proposals=freeze["proposals"], generator_freeze=freeze["generator_freeze"],
                          auto_substitution_enabled=False,
                          experiment="balanced DEV weights-only diagnostic; sparse validation, primary support gate failed",
                          validation_examples=len(examples["validation"]))
    args.output.mkdir(parents=True, exist_ok=False)
    model.save(args.output / "model.json")
    fit["threshold"] = model.threshold
    frozen = {**freeze, "model_sha256": hashlib.sha256((args.output / "model.json").read_bytes()).hexdigest(),
              "frozen_utc": datetime.now(UTC).isoformat(), "fit_performed": True,
              "threshold": model.threshold, "weights_only_diagnostic": True,
              "scope": "primary policy remains unsupported/disabled; sparse validation is not generalization evidence"}
    api["write"](args.output / "FREEZE.json", frozen)
    report = {"scope": frozen["scope"], "inputs": freeze["inputs"], "loaded": loaded,
              "partition": split, "fit": fit, "model_sha256": frozen["model_sha256"],
              "screened_publication_dev": replay([u for u in rows if not u.row.get("supplemental_raw_control")],
                                                  model, proposal_builder=builder),
              "resources": {"llm_spend_usd": 0, "gpu_used": False, "new_dependencies": []}}
    api["write"](args.output / "report.json", report)
    print(json.dumps({"report": str(args.output / "report.json"), "threshold": model.threshold,
                      "validation_examples": len(examples["validation"]), "model_sha256": frozen["model_sha256"]}))


if __name__ == "__main__":
    main()
