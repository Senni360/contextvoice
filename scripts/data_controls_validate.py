"""Validate all control WAVs, nine-field paired manifests, contexts and group metadata."""

import argparse
import json
from pathlib import Path

from contextvoice.data.controls import DEFAULT_ROOT, DEFAULT_RUN, write_json
from contextvoice.data.controls_validate import validate_controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_RUN / "validation.json")
    args = parser.parse_args()
    report = validate_controls(args.root)
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
