"""Build the 96-clip harder synthetic corpus using existing CPU Kokoro assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.data.hard_synth import (
    DEFAULT_MODELS,
    DEFAULT_ROOT,
    SEED,
    build_dataset,
    plan,
    validate_dataset,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "build", "validate"))
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--run", type=Path, default=Path("D:/contextvoice-data/runs/s2-hard-synth"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.action == "plan":
        result = plan()
    elif args.action == "validate":
        result = validate_dataset(args.output)
    else:
        result = build_dataset(args.output, models=args.models, seed=args.seed, run=args.run)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
