"""Deterministic, dependency-free text metrics; terms preserve written spelling."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass


def contains_term(text: str, term: str) -> bool:
    """Literal case-sensitive match bounded by Unicode word characters.

    Letters, digits and underscore cannot touch either end. Internal punctuation
    and spaces are literal: ``foo.ts`` and ``C++`` are never normalised.
    """
    if not isinstance(term, str) or not term or term != term.strip():
        raise ValueError("term must be a nonempty string without outer whitespace")
    return re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text) is not None


def normalize_words(text: str) -> list[str]:
    """NFKC, lowercase, remove Unicode punctuation, then split whitespace.

    Apostrophes and hyphens are removed, not replaced: ``can't`` -> ``cant``.
    Symbols (such as +) are retained. This policy is shared across every run.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    return "".join(c for c in text if not unicodedata.category(c).startswith("P")).split()


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """Levenshtein word distance with O(min(n, m)) memory."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(hypothesis, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def term_accuracy(hypothesis: str, target_terms: Iterable[str]) -> float | None:
    terms = list(dict.fromkeys(target_terms))
    return sum(contains_term(hypothesis, t) for t in terms) / len(terms) if terms else None


def false_context_terms(reference: str, hypothesis: str, context_terms: Iterable[str]) -> list[str]:
    """Distinct inserted context terms; repetitions count once per utterance."""
    return [
        t
        for t in dict.fromkeys(context_terms)
        if not contains_term(reference, t) and contains_term(hypothesis, t)
    ]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    # Empty reference: 0 for empty output; otherwise one error per inserted word.
    return edit_distance(ref, hyp) / max(1, len(ref))


@dataclass(frozen=True)
class TextMetrics:
    target_hits: int
    target_count: int
    term_acc: float | None
    term_fa: int
    false_terms: list[str]
    word_errors: int
    reference_words: int
    wer: float

    def to_dict(self) -> dict:
        return asdict(self)


def score_text(
    reference: str,
    hypothesis: str,
    target_terms: Iterable[str] = (),
    context_terms: Iterable[str] = (),
) -> TextMetrics:
    targets = list(dict.fromkeys(target_terms))
    for term in targets:
        if not contains_term(reference, term):
            raise ValueError(f"target term {term!r} is absent from reference")
    hits = sum(contains_term(hypothesis, term) for term in targets)
    false = false_context_terms(reference, hypothesis, context_terms)
    ref, hyp = normalize_words(reference), normalize_words(hypothesis)
    errors = edit_distance(ref, hyp)
    return TextMetrics(
        hits,
        len(targets),
        hits / len(targets) if targets else None,
        len(false),
        false,
        errors,
        len(ref),
        errors / max(1, len(ref)),
    )
