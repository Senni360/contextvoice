"""Versioned, reference-free features for one proposed span replacement."""

from __future__ import annotations

import math
import re
from difflib import SequenceMatcher

from contextvoice.fusion.policy import format_restoration
from contextvoice.types import Candidate, ContextBundle, Span

FEATURE_VERSION = 1
FEATURE_NAMES = (
    "candidate_score",
    "heard_score",
    "score_margin",
    "lexical_similarity",
    "compact_equal",
    "exact_spoken_form",
    "format_restoration",
    "spoken_form_competitors",
    "term_weight",
    "context_rank",
    "context_mentions",
    "heard_words",
    "candidate_words",
    "length_ratio",
    "code_structure",
    "source_context",
    "source_phonetic",
    "kind_identifier",
    "kind_file",
    "kind_proper_noun",
    "coding_cue",
    "context_size",
)
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_CODE_CUE = re.compile(
    r"\b(?:function|method|class|import|export|variable|schema|type|refactor|rename|"
    r"implement|parameter|module|file|component|API|endpoint|test|code|repository)\b",
    re.IGNORECASE,
)


def normal(text: str) -> str:
    return " ".join(_WORDS.findall(text.casefold()))


def _bounded(value: float, low: float = 0.0, high: float = 1.0) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("feature input must be finite")
    return max(low, min(high, value))


def extract_features(
    span: Span,
    candidate: Candidate,
    ctx: ContextBundle | None,
    *,
    transcript: str = "",
) -> dict[str, float]:
    """No reference, targets, dataset IDs, speaker or split enter this function.

    ``transcript`` is optional ASR text, never the reference. Candidate.term is
    preferred; otherwise resolve its text against the active context inventory.
    All features are bounded and use the exact same implementation at runtime.
    """
    terms = ctx.terms if ctx else []
    term = candidate.term or next((t for t in terms if t.text == candidate.text), None)
    heard, written = normal(span.heard), normal(candidate.text)
    forms = [normal(f) for f in (term.spoken_forms or [term.text])] if term else [written]
    heard_score = max(
        (_bounded(c.score) for c in span.candidates if c.text == span.heard), default=0.0
    )
    score = _bounded(candidate.score)
    ranked = sorted(terms, key=lambda t: (-_bounded(t.weight, 0, 10), t.text))
    rank = next((i for i, t in enumerate(ranked) if t.text == candidate.text), len(ranked))
    competitors = sum(
        any(normal(f) == heard for f in (t.spoken_forms or [t.text]))
        for t in terms
        if t.text != candidate.text
    )
    context_text = " ".join([ctx.summary, *ctx.snippets]) if ctx else ""
    mentions = len(re.findall(re.escape(candidate.text.casefold()), context_text.casefold()))
    kind = term.kind if term else "other"
    values = (
        score,
        heard_score,
        score - heard_score,
        max((SequenceMatcher(None, heard, f, autojunk=False).ratio() for f in forms), default=0),
        float(bool(heard) and heard.replace(" ", "") == written.replace(" ", "")),
        float(bool(heard) and heard in forms),
        float(format_restoration(span.heard, candidate.text)),
        min(competitors, 8) / 8,
        _bounded(term.weight, 0, 4) / 4 if term else 0.0,
        1 - rank / max(len(ranked), 1) if rank < len(ranked) else 0.0,
        min(mentions, 4) / 4,
        min(len(heard.split()), 8) / 8,
        min(len(written.split()), 8) / 8,
        min(len(heard), len(written)) / max(len(heard), len(written), 1),
        float(bool(re.search(r"[a-z][A-Z]|[_.\\/]", candidate.text))),
        float(candidate.source == "context"),
        float(candidate.source == "phonetic"),
        float(kind == "identifier"),
        float(kind == "file"),
        float(kind == "proper_noun"),
        float(bool(_CODE_CUE.search(transcript or context_text))),
        min(len(terms), 512) / 512,
    )
    return dict(zip(FEATURE_NAMES, map(float, values), strict=True))
