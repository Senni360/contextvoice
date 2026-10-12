"""Build/resume coding-controls using local Kokoro CPU assets only."""

import argparse
import json
from pathlib import Path

from contextvoice.data.controls import DEFAULT_MODELS, DEFAULT_ROOT, DEFAULT_RUN, build_controls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--models", type=Path, default=DEFAULT_MODELS)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--limit", type=int, help="cap published clips (20 for initial handoff)")
    parser.add_argument("--threads", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    print(
        json.dumps(
            build_controls(
                args.root,
                models=args.models,
                run_dir=args.run_dir,
                limit=args.limit,
                threads=args.threads,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
