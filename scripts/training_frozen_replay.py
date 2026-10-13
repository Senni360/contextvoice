"""Evaluate new TEST-only publications with an already frozen policy, no fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import runpy
from pathlib import Path
from time import perf_counter

from contextvoice.training import DecisionModel
from contextvoice.training.hard_real import load_hard_rows, replay, require_heldout, snapshot_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--ready", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    start = perf_counter()
    freeze = json.loads((args.run / "FREEZE.json").read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[1]
    for name, expected in freeze["code_sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"frozen inference code changed: {name}")
    model_path = args.run / "model.json"
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != freeze["model_sha256"]:
        raise ValueError("frozen artifact changed")
    model = DecisionModel.load(model_path)
    api = runpy.run_path(str(root / "scripts/training_hard_real.py"))
    builder = api["proposal_builder"](freeze["proposals"], freeze["generator_freeze"])
    args.output.mkdir(parents=True, exist_ok=False)
    paths, publication = api["publication"](args.ready, args.output / "publication")
    inputs = snapshot_inputs(paths, args.output / "inputs")
    rows, loaded = load_hard_rows(inputs, split="test")
    api["check_publication"](rows, publication)
    require_heldout(rows, model.metadata["dev_identities"])  # Strict new speakers AND sources.
    if not rows:
        raise ValueError("no eligible fresh TEST rows")
    report = {"scope": "fresh source/speaker-disjoint TEST; ASR-error-conditioned, not population accuracy",
              "fit_performed": False, "weights_only_diagnostic": freeze.get("weights_only_diagnostic", False),
              "model_sha256": freeze["model_sha256"], "inputs": inputs, "publication": publication,
              "loaded": loaded, **replay(rows, model, proposal_builder=builder),
              "wall_seconds": perf_counter()-start,
              "resources": {"llm_spend_usd": 0, "gpu_used": False, "new_dependencies": []}}
    api["write"](args.output / "report.json", report)
    print(json.dumps({"report": str(args.output / "report.json"), "model_sha256": freeze["model_sha256"],
                      "wall_seconds": report["wall_seconds"]}))


if __name__ == "__main__":
    main()
