"""Experimental, heard-first suggestions using TEXT-derived G2P, never audio.

Calling ``suggest`` is the opt-in. Candidate scores are similarity heuristics,
not probabilities or confidence. No candidate is automatically substituted.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from contextvoice.phonetics.g2p import g2p, spoken_text
from contextvoice.phonetics.phones import phone_distance
from contextvoice.types import Candidate, ContextBundle, Span, Term, Transcript

from .result import FusedTranscript

_WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
# Function words, negation and common syntax cannot be repair spans, including
# inside phrases. This deliberately sacrifices some identifier coverage.
_SYNTAX = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "nor",
        "not",
        "no",
        "never",
        "neither",
        "without",
        "none",
        "nothing",
        "nobody",
        "cannot",
        "can't",
        "don't",
        "doesn't",
        "didn't",
        "won't",
        "wouldn't",
        "shouldn't",
        "couldn't",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "haven't",
        "hasn't",
        "hadn't",
        "mustn't",
        "i",
        "me",
        "my",
        "mine",
        "we",
        "us",
        "our",
        "you",
        "your",
        "he",
        "him",
        "his",
        "she",
        "her",
        "it",
        "its",
        "they",
        "them",
        "their",
        "this",
        "that",
        "these",
        "those",
        "there",
        "here",
        "who",
        "whom",
        "whose",
        "which",
        "what",
        "when",
        "where",
        "why",
        "how",
        "is",
        "am",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "can",
        "could",
        "may",
        "might",
        "must",
        "shall",
        "should",
        "will",
        "would",
        "to",
        "of",
        "in",
        "on",
        "at",
        "by",
        "for",
        "from",
        "with",
        "as",
        "than",
        "then",
        "if",
        "else",
        "while",
        "return",
        "break",
        "continue",
        "try",
        "except",
        "finally",
        "import",
        "def",
        "class",
        "true",
        "false",
        "null",
        "none",
        "yes",
        "yeah",
        "okay",
        "well",
        "just",
        "like",
        "think",
        "use",
        "get",
        "set",
        "let",
        "var",
        "const",
    ]
)


@dataclass(frozen=True)
class SuggestionConfig:
    """DEV-only experimental bounds; freeze these before any TEST evaluation."""

    max_terms: int = 128
    max_forms: int = 3
    max_span_words: int = 3
    max_alternatives: int = 3
    max_spans: int = 8
    max_tokens: int = 256
    max_text_chars: int = 4096
    max_context_terms: int = 4096
    max_term_chars: int = 80
    min_lexical_similarity: float = 0.35
    max_proxy_distance: float = 0.24
    min_candidate_score: float = 0.68

    def __post_init__(self) -> None:
        for name, upper in (
            ("max_terms", 512),
            ("max_forms", 4),
            ("max_span_words", 3),
            ("max_alternatives", 5),
            ("max_spans", 16),
            ("max_tokens", 512),
            ("max_text_chars", 8192),
            ("max_context_terms", 8192),
            ("max_term_chars", 128),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"{name} must be an integer in [1, {upper}]")
        for name in ("min_lexical_similarity", "max_proxy_distance", "min_candidate_score"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite in [0, 1]")


def _normal(text: str) -> str:
    return " ".join(m.group().casefold().replace("’", "'") for m in _WORDS.finditer(text))


def _eligible(text: str) -> bool:
    words = list(_WORDS.finditer(text))
    return bool(words) and all(
        m.group().casefold().replace("’", "'") not in _SYNTAX
        and (len(m.group()) >= 4 or (len(m.group()) >= 3 and m.group().isupper()))
        for m in words
    )


def _inflection_change(left: str, right: str) -> bool:
    """Exclude number/tense/possessive/derivational grammar edits.

    This is a conservative string guard, not a morphological analyzer. It can
    sacrifice genuine lexical candidates sharing a stem; intent is unknown.
    """

    def stems(word: str) -> set[str]:
        result = {word}
        for suffix in ("s", "es", "d", "ed", "ing", "er", "est", "ly", "'s"):
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                stem = word[: -len(suffix)]
                result.update((stem, stem + "e"))
                if len(stem) > 3 and stem[-1] == stem[-2]:
                    result.add(stem[:-1])
        return result

    return any(a != b and stems(a) & stems(b) for a, b in zip(left.split(), right.split()))


def _unchanged(transcript: Transcript) -> FusedTranscript:
    spans = [Span(transcript.text, 0.0, 0.0)] if transcript.text else []
    return FusedTranscript(spans=spans, base=transcript, phones=None)


def _time(transcript: Transcript, matches: list, first: int, last: int) -> tuple[float, float]:
    # Copy actual ASR timestamps only when the entire token alignment agrees.
    labels = [(word, normal) for word in transcript.words for normal in _normal(word.text).split()]
    if [normal for _, normal in labels] != [_normal(m.group()) for m in matches]:
        return 0.0, 0.0
    if first and labels[first - 1][0] is labels[first][0]:
        return 0.0, 0.0
    if last + 1 < len(labels) and labels[last + 1][0] is labels[last][0]:
        return 0.0, 0.0
    words = [word for word, _ in labels[first : last + 1]]
    if any(
        not math.isfinite(w.start) or not math.isfinite(w.end) or w.start < 0 or w.end <= w.start
        for w in words
    ):
        return 0.0, 0.0
    if any(b.start < a.start or b.end < a.end for a, b in itertools.pairwise(words)):
        return 0.0, 0.0
    return words[0].start, words[-1].end


def suggest(
    transcript: Transcript,
    ctx: ContextBundle | None,
    *,
    config: SuggestionConfig | None = None,
) -> FusedTranscript:
    """Offer bounded exact context terms for manual/candidate-only review.

    Only heard ASR text and supplied pre-clip context enter candidate generation.
    G2P of BOTH strings is a pronunciation proxy, NOT observed acoustic phones.
    ``plain()`` always equals the original, including punctuation and whitespace.
    Heard score 1 is a retention/ranking convention, never ASR confidence; all
    alternative scores are uncalibrated similarity values. Missing G2P returns
    unchanged output. Unknown timestamps are 0,0, as in existing fusion.
    """
    cfg = config or SuggestionConfig()
    if not transcript.text or not ctx or not ctx.terms:
        return _unchanged(transcript)
    if len(transcript.text) > cfg.max_text_chars or len(ctx.terms) > cfg.max_context_terms:
        return _unchanged(transcript)
    matches = list(_WORDS.finditer(transcript.text))
    if len(matches) > cfg.max_tokens:
        return _unchanged(transcript)

    prepared: dict[str, tuple[Term, list[str]]] = {}
    for term in sorted(ctx.terms, key=lambda t: t.text):
        if (
            not term.text.strip()
            or len(term.text) > cfg.max_term_chars
            or any(c in term.text for c in "\r\n\t")
            or not math.isfinite(term.weight)
            or term.weight <= 0
            or not _eligible(term.text)
        ):
            continue
        # Recompute from strings; cached term.ipa has no provenance guarantee.
        forms = [term.text, *term.spoken_forms[: cfg.max_forms]]
        forms = list(
            dict.fromkeys(
                spoken_text(f) for f in forms if isinstance(f, str) and len(f) <= cfg.max_term_chars
            )
        )
        forms = [
            f for f in forms if _eligible(f) and len(_normal(f).split()) <= cfg.max_span_words
        ][: cfg.max_forms]
        if forms and term.text not in prepared:
            prepared[term.text] = (term, forms)
    # Relevance controls bounded search order only, never substitution or score.
    terms = sorted(prepared.values(), key=lambda p: (-p[0].weight, p[0].text))[: cfg.max_terms]
    protected = []
    for term in ctx.terms:
        if not term.text or len(term.text) > cfg.max_term_chars:
            continue
        protected.extend(
            m.span()
            for m in re.finditer(r"(?<![\w])" + re.escape(term.text) + r"(?![\w])", transcript.text)
        )
    proposals = []
    ipa_cache: dict[str, str] = {}

    def ipa(text: str) -> str:
        if text not in ipa_cache:
            ipa_cache[text] = g2p(text)
        return ipa_cache[text]

    try:
        for first, token in enumerate(matches):
            for last in range(first, min(len(matches), first + cfg.max_span_words)):
                if last > first and not re.fullmatch(
                    r"[ \t]+", transcript.text[matches[last - 1].end() : matches[last].start()]
                ):
                    break
                start, end = token.start(), matches[last].end()
                # Never take part of a snake/path/dotted/hyphenated identifier.
                if (
                    (start and transcript.text[start - 1] in "_/\\-")
                    or (end < len(transcript.text) and transcript.text[end] in "_/\\-")
                    or (
                        start
                        and transcript.text[start - 1] == "."
                        and start > 1
                        and transcript.text[start - 2].isalnum()
                    )
                    or (
                        end + 1 < len(transcript.text)
                        and transcript.text[end] == "."
                        and transcript.text[end + 1].isalnum()
                    )
                ):
                    continue
                if any(left < end and right > start for left, right in protected):
                    continue
                heard = transcript.text[start:end]
                if not _eligible(heard):
                    continue
                normal = _normal(heard)
                candidates = []
                for term, forms in terms:
                    if term.text == heard:
                        continue
                    best = -1.0
                    for form in forms:
                        other = _normal(form)
                        # Same word count avoids deletions, phrase expansion and
                        # neighboring syntax swallowed by phonetic similarity.
                        if len(other.split()) != last - first + 1:
                            continue
                        if _inflection_change(normal, other):
                            continue
                        lexical = SequenceMatcher(None, normal, other, autojunk=False).ratio()
                        if lexical < cfg.min_lexical_similarity:
                            continue
                        heard_ipa, form_ipa = ipa(heard), ipa(form)
                        if not heard_ipa or not form_ipa:
                            continue
                        distance = phone_distance(heard_ipa, form_ipa)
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
                    candidates.sort(key=lambda c: (-c.score, c.text))
                    proposals.append((start, end, first, last, candidates[: cfg.max_alternatives]))
    except (ImportError, OSError, RuntimeError):
        return _unchanged(transcript)
    # Strongest similarity first, then widest span, then location. Never change
    # text to break ties. Nonoverlapping selection caps review burden.
    proposals.sort(key=lambda p: (-p[4][0].score, -(p[3] - p[2]), p[0], p[1]))
    selected = []
    for proposal in proposals:
        if len(selected) >= cfg.max_spans:
            break
        if not any(a[0] < proposal[1] and a[1] > proposal[0] for a in selected):
            selected.append(proposal)
    spans, cursor = [], 0
    for start, end, first, last, alternatives in sorted(selected):
        if cursor < start:
            spans.append(Span(transcript.text[cursor:start], 0.0, 0.0))
        heard = transcript.text[start:end]
        begin, finish = _time(transcript, matches, first, last)
        spans.append(Span(heard, begin, finish, [Candidate(heard, 1.0, "asr"), *alternatives]))
        cursor = end
    if cursor < len(transcript.text):
        spans.append(Span(transcript.text[cursor:], 0.0, 0.0))
    return FusedTranscript(spans=spans, base=transcript, phones=None)
