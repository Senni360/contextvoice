"""Opt-in v3 code spelling suggestions; text G2P proxies, never acoustic evidence.

Ordinary language goes through frozen v2 unchanged. Only compound identifiers
authorize part folding. No aliases, reference labels or cached IPA enter this path.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from contextvoice.phonetics.g2p import g2p, spoken_text
from contextvoice.phonetics.phones import phone_distance
from contextvoice.types import Candidate, ContextBundle, Span, Transcript

from . import suggestions as v2
from .result import FusedTranscript

_IDENTIFIER = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[._/][A-Za-z][A-Za-z0-9]*)*")


@dataclass(frozen=True)
class CodeSuggestionConfig(v2.SuggestionConfig):
    """Retain v2 thresholds; bound the additional structural search separately."""

    max_code_parts: int = 4
    max_code_span_words: int = 2
    max_proxy_comparisons: int = 4096

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, upper in (
            ("max_code_parts", 4),
            ("max_code_span_words", 2),
            ("max_proxy_comparisons", 8192),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"{name} must be an integer in [1, {upper}]")


def _parts(text: str, limit: int) -> list[str]:
    if not _IDENTIFIER.fullmatch(text) or text.count("/") > 1:
        return []
    parts = spoken_text(text).casefold().split()
    if not 2 <= len(parts) <= limit or any(
        len(part) < 2 or not part.isalpha() or part in v2._SYNTAX for part in parts
    ):
        return []
    return parts


def _boundary(text: str, start: int, end: int) -> bool:
    """Never replace an identifier/path fragment or join heard punctuation."""
    return bool(
        (start and text[start - 1] in "_/\\-")
        or (end < len(text) and text[end] in "_/\\-")
        or (start > 1 and text[start - 1] == "." and text[start - 2].isalnum())
        or (end + 1 < len(text) and text[end] == "." and text[end + 1].isalnum())
    )


def suggest(
    transcript: Transcript,
    ctx: ContextBundle | None,
    *,
    config: CodeSuggestionConfig | None = None,
) -> FusedTranscript:
    """Offer exact pre-clip context terms, retaining heard FIRST and plain EXACT.

    A code-shaped context term supplies its own spaced/concatenated spelling
    forms. One or two adjacent lexical heard words can match those full forms.
    Function words remain excluded on both sides, even inside camel identifiers.
    Score is v2's uncalibrated lexical/G2P heuristic, not a probability. No
    observed phones are fabricated; no automatic selection is performed.
    """
    cfg = config or CodeSuggestionConfig()
    baseline = v2.suggest(transcript, ctx, config=cfg)
    if (
        not transcript.text
        or not ctx
        or not ctx.terms
        or len(transcript.text) > cfg.max_text_chars
        or len(ctx.terms) > cfg.max_context_terms
    ):
        return baseline
    matches = list(v2._WORDS.finditer(transcript.text))
    if len(matches) > cfg.max_tokens:
        return baseline

    prepared = {}
    for term in sorted(ctx.terms, key=lambda t: t.text):
        if (
            len(term.text) > cfg.max_term_chars
            or not math.isfinite(term.weight)
            or term.weight <= 0
            or term.text in prepared
        ):
            continue
        parts = _parts(term.text, cfg.max_code_parts)
        if parts:
            prepared[term.text] = (term, parts)
    terms = sorted(prepared.values(), key=lambda p: (-p[0].weight, p[0].text))[: cfg.max_terms]
    if not terms:
        return baseline
    protected = [
        match.span()
        for term in ctx.terms
        if term.text and len(term.text) <= cfg.max_term_chars
        for match in re.finditer(r"(?<![\w])" + re.escape(term.text) + r"(?![\w])", transcript.text)
    ]
    proposals = {}
    offset = 0
    for span in baseline.spans:
        if span.ambiguous:
            proposals[(offset, offset + len(span.heard))] = list(span.candidates[1:])
        offset += len(span.heard)
    ipa_cache = {}

    def ipa(text: str) -> str:
        if text not in ipa_cache:
            ipa_cache[text] = g2p(text)
        return ipa_cache[text]

    comparisons = 0
    try:
        for first, token in enumerate(matches):
            for last in range(
                first, min(len(matches), first + min(cfg.max_code_span_words, cfg.max_span_words))
            ):
                if last > first and not re.fullmatch(
                    r"[ \t]+", transcript.text[matches[last - 1].end() : matches[last].start()]
                ):
                    break
                start, end = token.start(), matches[last].end()
                if _boundary(transcript.text, start, end) or any(
                    left < end and right > start for left, right in protected
                ):
                    continue
                heard = transcript.text[start:end]
                heard_parts = spoken_text(heard).casefold().split()
                if not heard_parts or any(
                    len(part) < 2 or not part.isalpha() or part in v2._SYNTAX
                    for part in heard_parts
                ):
                    continue
                compact = "".join(heard_parts)
                if len(compact) < 4:
                    continue
                candidates = list(proposals.get((start, end), []))
                for term, parts in terms:
                    other = "".join(parts)
                    # A complete known component is not the entire identifier.
                    if compact != other and (
                        compact in other
                        or other in compact
                        or any(v2._inflection_change(compact, part) for part in parts)
                    ):
                        continue
                    if v2._inflection_change(compact, other) or (
                        len(heard_parts) == len(parts)
                        and v2._inflection_change(" ".join(heard_parts), " ".join(parts))
                    ):
                        continue
                    lexical = SequenceMatcher(None, compact, other, autojunk=False).ratio()
                    if lexical < cfg.min_lexical_similarity:
                        continue
                    best = -1.0
                    for form in list(dict.fromkeys((" ".join(parts), other)))[: cfg.max_forms]:
                        if comparisons >= cfg.max_proxy_comparisons:
                            break
                        comparisons += 1
                        left, right = ipa(heard), ipa(form)
                        if not left or not right:
                            continue
                        distance = phone_distance(left, right)
                        if (
                            not math.isfinite(distance)
                            or not 0 <= distance <= cfg.max_proxy_distance
                        ):
                            continue
                        score = 0.85 * (1 - distance) + 0.15 * lexical
                        if score >= cfg.min_candidate_score:
                            best = max(best, score)
                    if best >= cfg.min_candidate_score:
                        candidates.append(Candidate(term.text, best, "context", term))
                if candidates:
                    unique = {}
                    for candidate in candidates:
                        prior = unique.get(candidate.text)
                        if prior is None or candidate.score > prior.score:
                            unique[candidate.text] = candidate
                    proposals[(start, end)] = sorted(
                        unique.values(), key=lambda c: (-c.score, c.text)
                    )[: cfg.max_alternatives]
    except (ImportError, OSError, RuntimeError):
        return v2._unchanged(transcript)

    selected = []
    for (start, end), alternatives in sorted(
        proposals.items(), key=lambda p: (-p[1][0].score, -(p[0][1] - p[0][0]), p[0])
    ):
        if len(selected) >= cfg.max_spans:
            break
        if not any(a < end and b > start for a, b, _ in selected):
            selected.append((start, end, alternatives))
    spans, cursor = [], 0
    indexes = {match.start(): i for i, match in enumerate(matches)}
    ends = {match.end(): i for i, match in enumerate(matches)}
    for start, end, alternatives in sorted(selected):
        if cursor < start:
            spans.append(Span(transcript.text[cursor:start], 0.0, 0.0))
        heard = transcript.text[start:end]
        begin, finish = v2._time(transcript, matches, indexes[start], ends[end])
        spans.append(Span(heard, begin, finish, [Candidate(heard, 1.0, "asr"), *alternatives]))
        cursor = end
    if cursor < len(transcript.text):
        spans.append(Span(transcript.text[cursor:], 0.0, 0.0))
    return FusedTranscript(spans=spans, base=transcript, phones=None)
