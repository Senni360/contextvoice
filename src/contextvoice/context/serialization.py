"""JSON interchange matching the shared dataset context schema."""

# Invalid JSON schema values uniformly raise ValueError for callers of load_context.
# ruff: noqa: TRY004

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

from contextvoice.types import ContextBundle, Term

_KINDS = {"identifier", "file", "proper_noun", "jargon", "phrase", "other"}


def to_dict(bundle: ContextBundle) -> dict[str, Any]:
    return asdict(bundle)


def from_dict(value: dict[str, Any]) -> ContextBundle:
    """Load minimal fixture contexts too; absent optional fields use contract defaults."""
    if not isinstance(value, dict):
        raise ValueError("context must be a JSON object")
    summary = value.get("summary", "")
    snippets = value.get("snippets", [])
    if (
        not isinstance(summary, str)
        or not isinstance(snippets, list)
        or not all(isinstance(item, str) for item in snippets)
    ):
        raise ValueError("summary must be a string and snippets a list of strings")
    terms = []
    raw_terms = value.get("terms", [])
    if not isinstance(raw_terms, list):
        raise ValueError("terms must be a list")
    for raw in raw_terms:
        if not isinstance(raw, dict) or not isinstance(raw.get("text"), str):
            raise ValueError("each term must have string text")
        forms = raw.get("spoken_forms", [])
        if not isinstance(forms, list) or not all(isinstance(form, str) for form in forms):
            raise ValueError("spoken_forms must be a list of strings")
        weight = raw.get("weight", 1.0)
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("weight must be finite and nonnegative")
        kind, source, ipa = raw.get("kind", "other"), raw.get("source", ""), raw.get("ipa")
        if (
            not isinstance(kind, str)
            or kind not in _KINDS
            or not isinstance(source, str)
            or (ipa is not None and not isinstance(ipa, str))
        ):
            raise ValueError("invalid term kind, source, or ipa")
        terms.append(Term(raw["text"], list(forms), float(weight), kind, source, ipa))
    return ContextBundle(terms=terms, snippets=list(snippets), summary=summary)


def save_context(bundle: ContextBundle, path: str | Path) -> Path:
    """Save UTF-8 JSON; creates parent directories, preserves exact identifier case."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(to_dict(bundle), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target


def load_context(path: str | Path) -> ContextBundle:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8-sig")))
