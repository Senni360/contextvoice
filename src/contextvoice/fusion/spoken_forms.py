"""Optional whole dotted-token spelling variants layered over frozen code-v3.

The supplied context supplies every spelling. No target aliases, acoustic evidence,
or automatic replacement. Only an explicit dot structure authorizes this rule.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from contextvoice.phonetics.g2p import g2p
from contextvoice.phonetics.phones import phone_distance
from contextvoice.types import Candidate, ContextBundle, Span, Transcript

from . import code_suggestions as code
from . import suggestions as v2
from .result import FusedTranscript

_DOTTED = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*){1,3}")
_TOKENS = re.compile(
    r"(?<![\w./\\:@-])[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z][A-Za-z0-9]*){1,3}"
    r"(?![\w/\\@?:#-]|\.[A-Za-z0-9])"
)


@dataclass(frozen=True)
class SpokenFormConfig(code.CodeSuggestionConfig):
    """Keep all code-v3 bounds; whole dotted components require a close spelling."""

    min_component_similarity: float = 0.85

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.min_component_similarity) or not (
            0.85 <= self.min_component_similarity <= 1
        ):
            raise ValueError("min_component_similarity must be finite in [0.85, 1]")


def _component_pair(heard: str, written: str) -> tuple[str, str] | None:
    """Same dot structure and suffix, at most one changed non-suffix component."""
    left, right = heard.split("."), written.split(".")
    if len(left) != len(right) or left[-1].casefold() != right[-1].casefold():
        return None
    if any(part.casefold() in v2._SYNTAX for part in [*left, *right]):
        return None
    different = [(a, b) for a, b in zip(left, right) if a.casefold() != b.casefold()]
    if len(different) > 1:
        return None
    pair = different[0] if different else (left[0], right[0])
    if any(len(part) < 4 or not part.isalpha() for part in pair):
        return None
    if v2._inflection_change(pair[0].casefold(), pair[1].casefold()):
        return None
    return pair


def suggest(
    transcript: Transcript,
    ctx: ContextBundle | None,
    *,
    config: SpokenFormConfig | None = None,
) -> FusedTranscript:
    """Add whole dotted-token alternatives; keep all frozen baseline proposals.

    An unchanged suffix and one close lexical/G2P component let ``pakage.org``
    offer known ``package.org``. Paths, URLs, email fragments, inflections and
    component-only matches are excluded. All candidates retain heard FIRST;
    ``plain()`` stays byte-for-byte identical to ASR. Similarities are heuristic.
    """
    cfg = config or SpokenFormConfig()
    baseline = code.suggest(transcript, ctx, config=cfg)
    if (not transcript.text or not ctx or not ctx.terms
            or len(transcript.text) > cfg.max_text_chars
            or len(ctx.terms) > cfg.max_context_terms):
        return baseline
    words = list(v2._WORDS.finditer(transcript.text))
    if len(words) > cfg.max_tokens:
        return baseline
    prepared = {}
    for term in sorted(ctx.terms, key=lambda t: t.text):
        if (len(term.text) <= cfg.max_term_chars and _DOTTED.fullmatch(term.text)
                and math.isfinite(term.weight) and term.weight > 0):
            prepared.setdefault(term.text, term)
    terms = sorted(prepared.values(), key=lambda t: (-t.weight, t.text))[:cfg.max_terms]
    if not terms:
        return baseline
    occupied, offset = [], 0
    for span in baseline.spans:
        if span.ambiguous:
            occupied.append((offset, offset + len(span.heard)))
        offset += len(span.heard)
    protected = [(m.start(), m.end()) for term in ctx.terms
                 if term.text and len(term.text) <= cfg.max_term_chars
                 for m in re.finditer(r"(?<!\w)" + re.escape(term.text) + r"(?!\w)",
                                      transcript.text)]
    additions, comparisons = [], 0
    try:
        for token in _TOKENS.finditer(transcript.text):
            if len(occupied) + len(additions) >= cfg.max_spans:
                break
            start, end = token.span()
            if any(a < end and b > start for a, b in [*occupied, *protected]):
                continue
            candidates = []
            for term in terms:
                pair = _component_pair(token.group(), term.text)
                if not pair:
                    continue
                lexical = SequenceMatcher(None, pair[0].casefold(), pair[1].casefold(),
                                          autojunk=False).ratio()
                if lexical < cfg.min_component_similarity:
                    continue
                if comparisons >= cfg.max_proxy_comparisons:
                    break
                comparisons += 1
                left, right = g2p(pair[0]), g2p(pair[1])
                if not left or not right:
                    continue
                distance = phone_distance(left, right)
                if not math.isfinite(distance) or not 0 <= distance <= cfg.max_proxy_distance:
                    continue
                score = 0.85 * (1 - distance) + 0.15 * lexical
                if score >= cfg.min_candidate_score:
                    candidates.append(Candidate(term.text, score, "context", term))
            if candidates:
                alternatives = sorted(candidates, key=lambda c: (-c.score, c.text))[
                    :cfg.max_alternatives]
                additions.append((start, end, alternatives))
    except (ImportError, OSError, RuntimeError):
        return baseline
    if not additions:
        return baseline
    # Split only unchanged baseline spans; baseline alternative order is preserved.
    spans, offset = [], 0
    for span in baseline.spans:
        end = offset + len(span.heard)
        inside = [(a, b, candidates) for a, b, candidates in additions if offset <= a < b <= end]
        if not inside:
            spans.append(span)
        else:
            cursor = offset
            for start, finish, alternatives in inside:
                if cursor < start:
                    spans.append(Span(transcript.text[cursor:start], 0.0, 0.0))
                heard = transcript.text[start:finish]
                indexes = [i for i, word in enumerate(words)
                           if start <= word.start() and word.end() <= finish]
                begin, stop = v2._time(transcript, words, indexes[0], indexes[-1])
                spans.append(Span(heard, begin, stop,
                                  [Candidate(heard, 1.0, "asr"), *alternatives]))
                cursor = finish
            if cursor < end:
                spans.append(Span(transcript.text[cursor:end], 0.0, 0.0))
        offset = end
    return FusedTranscript(spans=spans, base=transcript, phones=None)
