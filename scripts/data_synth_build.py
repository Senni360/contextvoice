"""Run preparation, an early pilot, full synthesis, or validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "pilot", "build", "validate"])
    parser.add_argument("--root", type=Path, default=Path("D:/contextvoice-data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--per-repo", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--model", default="google/gemini-2.5-flash-lite")
    parser.add_argument("--context-backend", choices=["standin", "context"], default="standin")
    args = parser.parse_args()
    from contextvoice.data.synth_assets import prepare
    if args.action == "prepare":
        result = prepare(args.root)
        print(json.dumps({"repositories": len(result["repos"]), "tts": result["tts"]}, indent=2))
        return
    from contextvoice.data.synth import build_dataset, validate_dataset
    output = args.output or args.root / "datasets" / (
        "synth-coding-pilot" if args.action == "pilot" else "synth-coding")
    if args.action == "validate":
        result = validate_dataset(output)
    else:
        result = build_dataset(args.root, output, per_repo=3 if args.action == "pilot" else args.per_repo,
                               seed=args.seed, model=args.model, context_backend=args.context_backend)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
