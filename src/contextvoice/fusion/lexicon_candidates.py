"""Heard-first phonetic project candidates; scores are not probabilities.

Text G2P is a search proxy, not observed audio. No edits are selected here.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from contextvoice.context.collector import _clean
from contextvoice.context.project_lexicon import enrich_project_forms
from contextvoice.phonetics.g2p import g2p
from contextvoice.phonetics.phones import phone_distance, tokenize_ipa
from contextvoice.types import Candidate, ContextBundle, Span, Term, Transcript

from . import code_suggestions, suggestions
from .result import FusedTranscript

_WORDS = suggestions._WORDS
_SAFE_TERM = re.compile(r"(?:@[A-Za-z0-9_.-]+/)?[A-Za-z][A-Za-z0-9_. /-]{1,127}\Z")


@dataclass(frozen=True)
class LexiconConfig:
    max_terms: int = 256
    max_forms: int = 6
    max_search_forms: int = 48
    max_span_words: int = 6
    max_alternatives: int = 5
    max_spans: int = 16
    max_tokens: int = 256
    max_text_chars: int = 4096
    max_context_terms: int = 4096
    max_distance: float = 0.30
    min_score: float = 0.70
    language: str = "en-us"

    def __post_init__(self) -> None:
        if self.language not in {"en-us", "nl"}:
            raise ValueError("phonetic language must be en-us or nl")
        for name, upper in (
            ("max_terms", 512),
            ("max_forms", 12),
            ("max_search_forms", 256),
            ("max_span_words", 8),
            ("max_alternatives", 10),
            ("max_spans", 64),
            ("max_tokens", 512),
            ("max_text_chars", 8192),
            ("max_context_terms", 8192),
        ):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= upper:
                raise ValueError(f"{name} is outside its bounded range")
        for name in ("max_distance", "min_score"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite in [0, 1]")


@dataclass(frozen=True)
class LexiconMatch:
    term: Term
    spoken_form: str
    distance: float
    score: float

    @property
    def text(self) -> str:
        return self.term.text


class LexiconIndex:
    """Bounded phonetic key/length index; build once per prepared context.

    Exact phone keys bypass coarse ranking. Otherwise unit phone edit distance
    chooses a bounded shortlist, then the existing feature-weighted distance
    ranks it. Thus nearest is approximate outside that shortlist. No lexical
    similarity prerequisite hides spelling-distant sound-alikes.
    """

    def __init__(
        self,
        ctx: ContextBundle,
        *,
        config: LexiconConfig | None = None,
        phonemize: Callable[[str], str] | None = None,
    ):
        self.config = config or LexiconConfig()
        self.context_key = self.key_for(ctx)
        self._phonemize = phonemize or (lambda text: g2p(text, language=self.config.language))
        self._forms: list[tuple[Term, str, tuple[str, ...]]] = []
        self._keys: dict[tuple[str, ...], list[int]] = defaultdict(list)
        self._lengths: dict[int, list[int]] = defaultdict(list)
        self._queries: dict[str, list[LexiconMatch]] = {}
        self.available = True
        if len(ctx.terms) > self.config.max_context_terms:
            self.available = False
            return
        safe = [
            term
            for term in ctx.terms
            if _SAFE_TERM.fullmatch(term.text)
            and _clean(term.text) == term.text
            and math.isfinite(term.weight)
            and term.weight > 0
            and term.text.casefold() not in suggestions._SYNTAX
        ]
        unique = {}
        for term in sorted(safe, key=lambda term: (-term.weight, term.text)):
            unique.setdefault(term.text, term)
        bounded = ContextBundle(terms=list(unique.values())[: self.config.max_terms])
        try:
            for term in enrich_project_forms(bounded, max_forms=self.config.max_forms).terms:
                for form in term.spoken_forms[: self.config.max_forms]:
                    if len(form) > 256 or _clean(form) != form:
                        continue
                    key = tokenize_ipa(self._phonemize(form))
                    if not key or len(key) > 128:
                        continue
                    index = len(self._forms)
                    self._forms.append((term, form, key))
                    self._keys[key].append(index)
                    self._lengths[len(key)].append(index)
        except (ImportError, OSError, RuntimeError):
            self.available = False
            self._forms.clear()
            self._keys.clear()
            self._lengths.clear()

    @property
    def indexed_forms(self) -> int:
        return len(self._forms)

    @staticmethod
    def key_for(ctx: ContextBundle) -> tuple:
        return tuple(
            (term.text, tuple(term.spoken_forms), term.weight, term.kind) for term in ctx.terms
        )

    def search(self, heard: str, top_k: int = 5) -> list[LexiconMatch]:
        if type(top_k) is not int or not 0 <= top_k <= 32:
            raise ValueError("top_k must be in [0, 32]")
        if not top_k or not self.available or not heard or len(heard) > 256:
            return []
        if heard not in self._queries:
            try:
                key = tokenize_ipa(self._phonemize(heard))
            except (ImportError, OSError, RuntimeError):
                return []
            if not key or len(key) > 128:
                return []
            exact = self._keys.get(key, [])
            viable = [
                index
                for length, indexes in self._lengths.items()
                if abs(length - len(key)) / max(length, len(key)) <= self.config.max_distance
                for index in indexes
            ]
            # Exact matches are all retained even if several terms are homophones.
            coarse = sorted(
                viable,
                key=lambda index: (
                    Levenshtein.normalized_distance(key, self._forms[index][2]),
                    -self._forms[index][0].weight,
                    self._forms[index][0].text,
                    self._forms[index][1],
                ),
            )[: self.config.max_search_forms]
            matches: dict[str, LexiconMatch] = {}
            for index in dict.fromkeys([*exact, *coarse]):
                term, form, phones = self._forms[index]
                distance = phone_distance(key, phones)
                score = 1 - distance
                if distance > self.config.max_distance or score < self.config.min_score:
                    continue
                match = LexiconMatch(term, form, distance, score)
                previous = matches.get(term.text)
                if previous is None or (distance, form) < (previous.distance, previous.spoken_form):
                    matches[term.text] = match
            ranked = sorted(
                matches.values(), key=lambda match: (-match.score, -match.term.weight, match.text)
            )
            # Bounded per-instance cache contains only heard fragments, not logs.
            if len(self._queries) >= 2048:
                self._queries.clear()
            self._queries[heard] = ranked
        return self._queries[heard][:top_k]


def suggest(
    transcript: Transcript,
    ctx: ContextBundle | None,
    *,
    config: LexiconConfig | None = None,
    index: LexiconIndex | None = None,
) -> FusedTranscript:
    """Union v3 proposals with longer phonetic matches; heard stays first/plain exact.

    Caller must supply only pre-clip context. Correct existing identifiers are
    protected. Non-overlap selection can hide overlapping proposals; evaluation
    reports emitted coverage, not a hypothetical union or acceptance.
    """
    cfg = config or (index.config if index is not None else LexiconConfig())
    if index is not None and ctx is not None and index.context_key != LexiconIndex.key_for(ctx):
        raise ValueError("prepared lexicon index does not match supplied context")
    if (
        not transcript.text
        or not ctx
        or not ctx.terms
        or len(transcript.text) > cfg.max_text_chars
        or len(ctx.terms) > cfg.max_context_terms
    ):
        return suggestions._unchanged(transcript)
    words = list(_WORDS.finditer(transcript.text))
    if len(words) > cfg.max_tokens:
        return suggestions._unchanged(transcript)
    prepared = index or LexiconIndex(ctx, config=cfg)
    if not prepared.available:
        return suggestions._unchanged(transcript)
    baseline = code_suggestions.suggest(transcript, ctx)
    proposals = {}
    offset = 0
    for span in baseline.spans:
        if span.ambiguous:
            proposals[(offset, offset + len(span.heard))] = list(span.candidates[1:])
        offset += len(span.heard)
    protected = [
        match.span()
        for term in ctx.terms
        if term.text and len(term.text) <= 128
        for match in re.finditer(
            r"(?<![\w./-])" + re.escape(term.text) + r"(?![\w/-])", transcript.text
        )
    ]
    for first, word in enumerate(words):
        for last in range(first, min(len(words), first + cfg.max_span_words)):
            if last > first and not re.fullmatch(
                r"[ \t]+", transcript.text[words[last - 1].end() : words[last].start()]
            ):
                break
            start, end = word.start(), words[last].end()
            if code_suggestions._boundary(transcript.text, start, end) or any(
                left < end and right > start for left, right in protected
            ):
                continue
            heard = transcript.text[start:end]
            if last == first and (heard.casefold() in suggestions._SYNTAX or len(heard) < 3):
                continue
            alternatives = list(proposals.get((start, end), []))
            for match in prepared.search(heard, top_k=cfg.max_alternatives):
                if match.text == heard:
                    continue
                # Do not expand an exact component into a full compound name.
                normal = " ".join(heard.casefold().split())
                parts = match.spoken_form.casefold().split()
                if len(parts) > 1 and normal in parts:
                    continue
                alternatives.append(Candidate(match.text, match.score, "context", match.term))
            if alternatives:
                unique = {}
                for candidate in alternatives:
                    if (
                        candidate.text not in unique
                        or unique[candidate.text].score < candidate.score
                    ):
                        unique[candidate.text] = candidate
                proposals[(start, end)] = sorted(
                    unique.values(), key=lambda candidate: (-candidate.score, candidate.text)
                )[: cfg.max_alternatives]
    selected = []
    for (start, end), alternatives in sorted(
        proposals.items(), key=lambda item: (-item[1][0].score, -(item[0][1] - item[0][0]), item[0])
    ):
        if len(selected) >= cfg.max_spans:
            break
        if not any(left < end and right > start for left, right, _ in selected):
            selected.append((start, end, alternatives))
    spans, cursor = [], 0
    starts = {word.start(): i for i, word in enumerate(words)}
    ends = {word.end(): i for i, word in enumerate(words)}
    for start, end, alternatives in sorted(selected):
        if cursor < start:
            spans.append(Span(transcript.text[cursor:start], 0.0, 0.0))
        heard = transcript.text[start:end]
        begin, finish = suggestions._time(transcript, words, starts[start], ends[end])
        spans.append(Span(heard, begin, finish, [Candidate(heard, 1.0, "asr"), *alternatives]))
        cursor = end
    if cursor < len(transcript.text):
        spans.append(Span(transcript.text[cursor:], 0.0, 0.0))
    return FusedTranscript(spans=spans, base=transcript, phones=None)
