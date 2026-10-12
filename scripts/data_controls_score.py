"""Quantify paired false insertion using decoding predictions; never invokes models."""

import argparse
from pathlib import Path

from contextvoice.data.controls import DEFAULT_ROOT, DEFAULT_RUN, write_json
from contextvoice.data.controls_score import score_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--condition", choices=["clean", "noise"])
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN / "paired-report.json")
    args = parser.parse_args()
    report = score_predictions(
        args.root, args.predictions, split=args.split, condition=args.condition
    )
    write_json(args.output, report)
    print(f"Wrote {len(report['utterances'])} scored outputs to {args.output}")


if __name__ == "__main__":
    main()
