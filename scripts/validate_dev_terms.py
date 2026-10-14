"""Validate the public developer lexicon (``data/lexicon/dev_terms.jsonl``).

Checks: one JSON object per line, required keys with the right types, non-empty ``term``
and ``spoken``, at least one spoken form, at most four misheard forms, no misheard form
equal to the term or to a spoken form, and globally unique terms.  Prints a count by
category.  Exits non-zero on any problem.

Usage::

    python scripts/validate_dev_terms.py [--path data/lexicon/dev_terms.jsonl]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_PATH = REPO / "data" / "lexicon" / "dev_terms.jsonl"
REQUIRED = ("term", "category", "spoken", "misheard", "notes")
MAX_MISHEARD = 4
MAX_SPOKEN = 4


def validate(path: Path) -> tuple[dict, list[str]]:
    problems: list[str] = []
    seen: dict[str, int] = {}
    categories: Counter = Counter()
    with_misheard = 0
    total = 0
    if not path.exists():
        return {}, [f"missing file: {path}"]
    with path.open(encoding="utf-8") as stream:
        for number, raw in enumerate(stream, start=1):
            line = raw.strip()
            if not line:
                problems.append(f"line {number}: blank line")
                continue
            total += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                problems.append(f"line {number}: invalid JSON ({error.msg})")
                continue
            if not isinstance(record, dict):
                problems.append(f"line {number}: not a JSON object")
                continue
            for key in REQUIRED:
                if key not in record:
                    problems.append(f"line {number}: missing key {key!r}")
            term = record.get("term")
            if not isinstance(term, str) or not term.strip():
                problems.append(f"line {number}: empty term")
                continue
            if term in seen:
                problems.append(f"line {number}: duplicate term {term!r} (first on line {seen[term]})")
                continue
            seen[term] = number
            category = record.get("category")
            if not isinstance(category, str) or not category.strip():
                problems.append(f"line {number}: empty category for {term!r}")
            else:
                categories[category] += 1
            spoken = record.get("spoken")
            if (
                not isinstance(spoken, list)
                or not spoken
                or not all(isinstance(item, str) and item.strip() for item in spoken)
            ):
                problems.append(f"line {number}: {term!r} has no usable spoken forms")
                spoken = []
            if len(spoken) > MAX_SPOKEN:
                problems.append(f"line {number}: {term!r} has {len(spoken)} spoken forms")
            misheard = record.get("misheard")
            if not isinstance(misheard, list) or not all(
                isinstance(item, str) and item.strip() for item in misheard
            ):
                problems.append(f"line {number}: {term!r} has a malformed misheard list")
                misheard = []
            if len(misheard) > MAX_MISHEARD:
                problems.append(f"line {number}: {term!r} has {len(misheard)} misheard forms")
            if misheard:
                with_misheard += 1
            folded_spoken = {item.casefold() for item in spoken}
            for variant in misheard:
                if variant.casefold() == term.casefold():
                    problems.append(f"line {number}: {term!r} misheard repeats the term")
                if variant.casefold() in folded_spoken:
                    problems.append(
                        f"line {number}: {term!r} misheard {variant!r} repeats a spoken form"
                    )
            if not isinstance(record.get("notes"), str):
                problems.append(f"line {number}: {term!r} notes is not a string")
    summary = {
        "path": str(path),
        "lines": total,
        "terms": len(seen),
        "categories": len(categories),
        "terms_with_misheard": with_misheard,
        "terms_without_misheard": len(seen) - with_misheard,
        "count_by_category": dict(sorted(categories.items(), key=lambda item: (-item[1], item[0]))),
    }
    return summary, problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--min-terms", type=int, default=4000)
    args = parser.parse_args(argv)
    summary, problems = validate(args.path)
    if summary:
        for key, value in summary.items():
            if key == "count_by_category":
                print("count_by_category:")
                for category, count in value.items():
                    print(f"  {category}: {count}")
            else:
                print(f"{key}: {value}")
    if not problems and summary.get("terms", 0) < args.min_terms:
        problems.append(f"only {summary.get('terms', 0)} terms, need >= {args.min_terms}")
    if problems:
        print(f"\nFAILED with {len(problems)} problem(s):", file=sys.stderr)
        for problem in problems[:40]:
            print(f"  {problem}", file=sys.stderr)
        print("\nFAILED", file=sys.stderr)
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
