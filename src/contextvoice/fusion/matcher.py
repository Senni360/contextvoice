"""Timed phone evidence + ASR confidence + context relevance, without an LLM."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise

from contextvoice.types import Candidate, ContextBundle, PhoneSeq, Span, Term, Transcript

from .adapters import G2P, PhoneDistance, PhoneticsAdapter
from .config import FusionConfig
from .policy import AliasEvidence, alias_authorized, format_restoration
from .result import FusedTranscript

_WORDS = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_SILENCE = {"sil", "sp", "<sil>", "<pad>", "<blank>", "|"}


def _normal(text: str) -> str:
    return " ".join(match.group().casefold().replace("’", "'") for match in _WORDS.finditer(text))


def _confidence(value: float) -> float:
    # Engines without confidence use 1.0. Invalid confidence also fails closed.
    return float(value) if math.isfinite(value) and 0 <= value <= 1 else 1.0


@dataclass
class _Token:
    start: int
    end: int
    normal: str
    word: int | None = None


@dataclass
class _Form:
    text: str
    normal: str
    cached_ipa: str | None


@dataclass
class _Term:
    term: Term
    forms: list[_Form]


@dataclass
class _Proposal:
    start: int
    end: int
    start_time: float
    end_time: float
    candidates: list[Candidate]
    exact: bool
    replaces: bool
    words: int


def _tokens(transcript: Transcript) -> list[_Token]:
    tokens = [
        _Token(m.start(), m.end(), _normal(m.group())) for m in _WORDS.finditer(transcript.text)
    ]
    labels = [
        (normal, index)
        for index, word in enumerate(transcript.words)
        for normal in _normal(word.text).split()
    ]
    # Never guess word timestamps when text and hypotheses disagree. Exact
    # mappings still work, but acoustic corrections require reliable alignment.
    if [token.normal for token in tokens] == [label[0] for label in labels]:
        for token, (_, index) in zip(tokens, labels):
            token.word = index
    return tokens


def _prepare(ctx: ContextBundle, config: FusionConfig) -> list[_Term]:
    by_text: dict[str, _Term] = {}
    for term in sorted(ctx.terms, key=lambda t: (-t.weight, t.text)):
        if not term.text.strip() or not math.isfinite(term.weight):
            continue
        if term.weight < config.min_term_weight or term.weight <= 0:
            continue
        if term.text not in by_text:
            by_text[term.text] = _Term(term, [])
        prepared = by_text[term.text]
        forms = term.spoken_forms or [term.text]
        for index, form in enumerate(forms):
            normal = _normal(form)
            if normal and not any(f.normal == normal for f in prepared.forms):
                prepared.forms.append(_Form(form, normal, term.ipa if index == 0 else None))
    # The cap bounds acoustic search only. Truncation must not turn a shared
    # spoken form into a supposedly unique deterministic mapping.
    return list(by_text.values())


def _protected(text: str, ctx: ContextBundle) -> list[tuple[int, int]]:
    """Already-correct written terms must not be replaced, even by subspans."""
    ranges: list[tuple[int, int]] = []
    for term in ctx.terms:
        if not term.text.strip():
            continue
        for match in re.finditer(re.escape(term.text), text):
            start, end = match.span()
            if start and (text[start - 1].isalnum() or text[start - 1] == "_"):
                continue
            if end < len(text) and (text[end].isalnum() or text[end] == "_"):
                continue
            ranges.append((start, end))
    return ranges


def _timing(
    transcript: Transcript,
    tokens: list[_Token],
    first: int,
    last: int,
) -> tuple[float, float, float] | None:
    window = tokens[first : last + 1]
    if any(token.word is None for token in window):
        return None
    # WordHyp can contain a phrase or filename. Do not assign its whole audio
    # to only one token of that hypothesis.
    if first and tokens[first - 1].word == window[0].word:
        return None
    if last + 1 < len(tokens) and tokens[last + 1].word == window[-1].word:
        return None
    indices = sorted({token.word for token in window})
    words = [transcript.words[index] for index in indices]
    if any(
        not math.isfinite(word.start)
        or not math.isfinite(word.end)
        or word.start < 0
        or word.end <= word.start
        for word in words
    ):
        return None
    if any(right.start < left.start or right.end < left.end for left, right in pairwise(words)):
        return None
    return words[0].start, words[-1].end, sum(_confidence(w.prob) for w in words) / len(words)


def _phone_evidence(
    phones: PhoneSeq,
    start: float,
    end: float,
    config: FusionConfig,
    *,
    min_phones: int | None = None,
) -> str | None:
    selected = sorted(
        (
            phone
            for phone in phones.phones
            if math.isfinite(phone.start)
            and math.isfinite(phone.end)
            and phone.start >= 0
            and phone.end > phone.start
            and start <= (phone.start + phone.end) / 2 < end
            and phone.symbol.strip()
            and phone.symbol.strip() not in _SILENCE
        ),
        key=lambda phone: (phone.start, phone.end),
    )
    if len(selected) < (config.min_phones if min_phones is None else min_phones):
        return None
    durations = [min(end, p.end) - max(start, p.start) for p in selected]
    confidence = sum(
        duration * (p.prob if math.isfinite(p.prob) and 0 <= p.prob <= 1 else 0.0)
        for p, duration in zip(selected, durations)
    ) / sum(durations)
    if confidence < config.min_phone_confidence:
        return None
    covered, cursor = 0.0, start
    for phone in selected:
        left, right = max(start, phone.start), min(end, phone.end)
        covered += max(0.0, right - max(cursor, left))
        cursor = max(cursor, right)
    if covered / (end - start) < config.min_phone_coverage:
        return None
    return " ".join(phone.symbol for phone in selected)


def _ranked_candidates(
    heard: str,
    confidence: float,
    candidates: list[Candidate],
    replace: bool,
    config: FusionConfig,
) -> list[Candidate]:
    ranked = sorted(candidates, key=lambda c: (-c.score, c.text))[: config.max_alternatives]
    asr_score = confidence if replace else max(confidence, min(1.0, ranked[0].score + 0.01))
    original = Candidate(heard, min(asr_score, ranked[0].score) if replace else asr_score, "asr")
    return [ranked[0], original, *ranked[1:]] if replace else [original, *ranked]


def _proposal(
    transcript: Transcript,
    tokens: list[_Token],
    first: int,
    last: int,
    terms: list[_Term],
    exact_forms: dict[str, list[_Term]],
    phones: PhoneSeq | None,
    config: FusionConfig,
    adapter: PhoneticsAdapter,
    alias_evidence: AliasEvidence | None,
) -> _Proposal | None:
    start, end = tokens[first].start, tokens[last].end
    heard = transcript.text[start:end]
    normal = " ".join(token.normal for token in tokens[first : last + 1])
    timing = _timing(transcript, tokens, first, last)
    begin, finish, confidence = timing or (0.0, 0.0, 1.0)
    exact = exact_forms.get(normal, [])
    ambiguous_forms = {_normal(form) for form in config.ambiguous_spoken_forms}
    if config.exact_mappings and exact:
        candidates = [Candidate(p.term.text, 1.0, "context", p.term) for p in exact]
        # A shared spoken form cannot deterministically identify one written
        # term. Relevance alone never breaks this tie.
        replace = len(candidates) == 1 and (
            (normal not in ambiguous_forms and format_restoration(heard, exact[0].term.text))
            or alias_authorized(transcript, start, end, exact[0].term, config.mode, alias_evidence)
        )
        return _Proposal(
            start,
            end,
            begin,
            finish,
            _ranked_candidates(heard, confidence, candidates, replace, config),
            True,
            replace,
            last - first + 1,
        )
    if phones is None or timing is None or confidence > config.max_asr_confidence:
        return None
    observed = _phone_evidence(phones, begin, finish, config)
    if observed is None:
        return None
    # Every ASR word in a multiword span needs local evidence. Coverage of a
    # neighboring word alone must not license deletion of an uncovered word.
    for index in {token.word for token in tokens[first : last + 1]}:
        word = transcript.words[index]
        if _phone_evidence(phones, word.start, word.end, config, min_phones=1) is None:
            return None
    candidates: list[Candidate] = []
    gains: dict[str, float | None] = {}
    restorations: dict[str, bool] = {}
    baseline_distance: float | None = None
    baseline_loaded = False
    plausible: list[tuple[_Term, list[_Form]]] = []
    for prepared in terms:
        forms = []
        for form in prepared.forms:
            word_delta = abs(len(form.normal.split()) - (last - first + 1))
            if word_delta > config.max_word_count_delta:
                continue
            lexical = SequenceMatcher(None, normal, form.normal, autojunk=False).ratio()
            threshold = (
                max(config.min_lexical_similarity, config.min_word_count_similarity)
                if word_delta
                else config.min_lexical_similarity
            )
            if lexical < threshold:
                continue
            forms.append(form)
        if forms:
            plausible.append((prepared, forms))
    search_complete = len(plausible) <= config.max_terms
    for prepared, forms in plausible[: config.max_terms]:
        best_score, best_gain, best_restoration = -1.0, None, False
        for form in forms:
            ipa = form.cached_ipa or adapter.ipa(form.text)
            if not ipa:
                continue
            distance = adapter.distance(observed, ipa)
            if distance > config.max_phone_distance:
                continue
            relevance = prepared.term.weight / (1 + prepared.term.weight)
            score = 0.76 * (1 - distance) + 0.16 * (1 - confidence) + 0.08 * relevance
            if score < config.min_candidate_score:
                continue
            if not baseline_loaded:
                baseline_ipa = adapter.ipa(heard)
                baseline_distance = (
                    adapter.distance(observed, baseline_ipa) if baseline_ipa else None
                )
                baseline_loaded = True
            gain = baseline_distance - distance if baseline_distance is not None else None
            if score > best_score:
                best_score, best_gain = score, gain
                best_restoration = form.normal not in ambiguous_forms and format_restoration(
                    form.text, prepared.term.text
                )
        if best_score >= config.min_candidate_score:
            candidates.append(Candidate(prepared.term.text, best_score, "phonetic", prepared.term))
            gains[prepared.term.text] = best_gain
            restorations[prepared.term.text] = best_restoration
    if not candidates:
        return None
    candidates.sort(key=lambda c: (-c.score, c.text))
    winner = candidates[0]
    margin = winner.score - candidates[1].score if len(candidates) > 1 else 1.0
    gain = gains[winner.text]
    replace = (
        search_complete
        and winner.score >= config.min_replace_score
        and margin >= config.ambiguity_margin
        and gain is not None
        and gain > 0
        and gain >= config.min_acoustic_gain
        and (
            restorations[winner.text]
            or alias_authorized(transcript, start, end, winner.term, config.mode, alias_evidence)
        )
    )
    return _Proposal(
        start,
        end,
        begin,
        finish,
        _ranked_candidates(heard, confidence, candidates, replace, config),
        False,
        replace,
        last - first + 1,
    )


def _unchanged(transcript: Transcript, tokens: list[_Token], start: int, end: int) -> Span:
    indices = [i for i, token in enumerate(tokens) if token.start >= start and token.end <= end]
    timing = _timing(transcript, tokens, indices[0], indices[-1]) if indices else None
    begin, finish, confidence = timing or (0.0, 0.0, 1.0)
    text = transcript.text[start:end]
    return Span(text, begin, finish, [Candidate(text, confidence, "asr")])


def _fuse(
    transcript: Transcript,
    phones: PhoneSeq | None,
    ctx: ContextBundle | None,
    config: FusionConfig,
    adapter: PhoneticsAdapter,
    alias_evidence: AliasEvidence | None = None,
) -> FusedTranscript:
    if not transcript.text:
        return FusedTranscript([], transcript, phones)
    tokens = _tokens(transcript)
    if ctx is None or not ctx.terms:
        return FusedTranscript(
            [_unchanged(transcript, tokens, 0, len(transcript.text))], transcript, phones
        )
    terms = _prepare(ctx, config)
    exact_forms: dict[str, list[_Term]] = {}
    for term in terms:
        for form in term.forms:
            exact_forms.setdefault(form.normal, []).append(term)
    protected = _protected(transcript.text, ctx)
    proposals: list[_Proposal] = []
    for first in range(len(tokens)):
        for last in range(first, min(len(tokens), first + config.max_span_words)):
            if last > first:
                separator = transcript.text[tokens[last - 1].end : tokens[last].start]
                if not separator or any(char not in " \t" for char in separator):
                    break  # Do not swallow punctuation, newlines or sentence boundaries.
            start, end = tokens[first].start, tokens[last].end
            # Do not rewrite the prefix of a dotted/path/snake identifier. It
            # would duplicate suffixes (AuthProvider.tsx.tsx) or corrupt paths.
            if (
                start > 1
                and transcript.text[start - 1] in "._/\\"
                and (transcript.text[start - 2].isalnum() or transcript.text[start - 2] == "_")
            ):
                continue
            if (
                end + 1 < len(transcript.text)
                and transcript.text[end] in "._/\\"
                and (transcript.text[end + 1].isalnum() or transcript.text[end + 1] == "_")
            ):
                continue
            if any(left < end and right > start for left, right in protected):
                continue
            proposal = _proposal(
                transcript,
                tokens,
                first,
                last,
                terms,
                exact_forms,
                phones,
                config,
                adapter,
                alias_evidence,
            )
            if proposal is not None:
                proposals.append(proposal)
    # Prefer explicit mappings and the most specific exact phrase. An ambiguous
    # full phrase also blocks a shorter mapping inside it. Acoustic corrections
    # take precedence over merely suggested acoustic alternatives.
    proposals.sort(
        key=lambda p: (
            not p.exact,
            -p.words if p.exact else -int(p.replaces),
            -p.candidates[0].score,
            -p.words,
            p.start,
            p.end,
        )
    )
    selected: list[_Proposal] = []
    for proposal in proposals:
        if not any(p.start < proposal.end and p.end > proposal.start for p in selected):
            selected.append(proposal)
    selected.sort(key=lambda p: p.start)
    spans: list[Span] = []
    cursor = 0
    for proposal in selected:
        if cursor < proposal.start:
            spans.append(_unchanged(transcript, tokens, cursor, proposal.start))
        spans.append(
            Span(
                transcript.text[proposal.start : proposal.end],
                proposal.start_time,
                proposal.end_time,
                proposal.candidates,
            )
        )
        cursor = proposal.end
    if cursor < len(transcript.text):
        spans.append(_unchanged(transcript, tokens, cursor, len(transcript.text)))
    return FusedTranscript(spans, transcript, phones)


def fuse(
    transcript: Transcript,
    phones: PhoneSeq | None,
    ctx: ContextBundle | None,
    *,
    config: FusionConfig | None = None,
    g2p: G2P | None = None,
    distance: PhoneDistance | None = None,
    alias_evidence: AliasEvidence | None = None,
) -> FusedTranscript:
    """Fuse conservatively; phone and ASR timestamps must share an audio origin.

    Exact unique forms restore code formatting at any ASR confidence. Other
    aliases remain suggestions unless identifier intent is explicitly supplied.
    Nonexact replacement also needs timed acoustic evidence that
    improves on G2P of the heard phrase. Backend functions are injectable;
    defaults lazily adapt contextvoice.phonetics when that module is installed.
    """
    return _fuse(
        transcript,
        phones,
        ctx,
        config or FusionConfig(),
        PhoneticsAdapter(g2p, distance),
        alias_evidence,
    )


def fuse_no_phones(
    transcript: Transcript,
    ctx: ContextBundle | None,
    *,
    config: FusionConfig | None = None,
    alias_evidence: AliasEvidence | None = None,
) -> FusedTranscript:
    """No-phone ablation: guarded exact mappings/suggestions; no G2P calls.

    This is a lexical/context baseline, not a phonetic method. Set
    config.exact_mappings=False for a lossless ASR-only baseline.
    """
    return _fuse(
        transcript, None, ctx, config or FusionConfig(), PhoneticsAdapter(), alias_evidence
    )
