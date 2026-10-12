"""A common ASR/context shortlist for recognized-phone versus no-phone choice.

The shortlist is generated without phones. Both routes keep the same lexical,
semantic, timing and boundary restrictions; only one adds acoustic admissibility.
"""

from __future__ import annotations

from dataclasses import replace
from difflib import SequenceMatcher

from contextvoice.fusion.matcher import _normal, _prepare, _protected, _timing, _tokens
from contextvoice.fusion.result import FusedTranscript
from contextvoice.types import Candidate, Span

from .controls import matched_fusion, orthographic_candidate
from .experiment import no_phone_choice
from .spans import ConstrainedSpanDecoder, _boundary_safe, _observed


def common_candidates(transcript, ctx, config):
    """Build the entire common candidate universe from ASR text/context only."""
    base, _, _ = matched_fusion(transcript, None, ctx, config)
    if ctx is None or not ctx.terms:
        return base
    proposals, cursor = [], 0
    for span in base.spans:
        end = cursor + len(span.heard)
        if span.ambiguous:
            # Exact guarded suggestions and accepted formatting have priority.
            proposals.append((cursor, end, replace(span), True, 1.0))
        cursor = end
    protected = _protected(transcript.text, ctx)
    tokens = _tokens(transcript)
    terms = _prepare(ctx, config)[: config.max_terms]
    for first in range(len(tokens)):
        for last in range(first, min(len(tokens), first + config.max_span_words)):
            if last > first:
                gap = transcript.text[tokens[last - 1].end : tokens[last].start]
                if not gap or any(char not in " \t" for char in gap):
                    break
            start, end = tokens[first].start, tokens[last].end
            if any(left < end and right > start for left, right in protected):
                continue
            if any(left < end and right > start for left, right, _, exact, _ in proposals if exact):
                continue
            timing = _timing(transcript, tokens, first, last)
            if timing is None or timing[2] > config.max_asr_confidence:
                continue
            heard = transcript.text[start:end]
            normal = _normal(heard)
            count = last - first + 1
            candidates = []
            for prepared in terms:
                term = prepared.term
                candidate = Candidate(term.text, 0, "lexical-common", term)
                if not orthographic_candidate(candidate, config) or not _boundary_safe(
                    heard, term.text
                ):
                    continue
                score = 0.0
                for form in prepared.forms:
                    delta = abs(len(form.normal.split()) - count)
                    if delta > config.max_word_count_delta:
                        continue
                    threshold = (
                        max(config.min_lexical_similarity, config.min_word_count_similarity)
                        if delta
                        else config.min_lexical_similarity
                    )
                    similarity = SequenceMatcher(None, normal, form.normal, autojunk=False).ratio()
                    if similarity >= threshold:
                        score = max(score, similarity)
                if score and term.text != heard:
                    candidates.append(replace(candidate, score=score))
            candidates.sort(key=lambda c: (-c.score, -c.term.weight, c.text))
            if candidates:
                span = Span(
                    heard,
                    timing[0],
                    timing[1],
                    [Candidate(heard, timing[2], "asr"), *candidates[: config.max_alternatives]],
                )
                proposals.append((start, end, span, False, candidates[0].score))
    proposals.sort(key=lambda p: (not p[3], -p[4], -(p[1] - p[0]), p[0], p[1]))
    selected = []
    for proposal in proposals:
        if not any(p[0] < proposal[1] and p[1] > proposal[0] for p in selected):
            selected.append(proposal)
    spans, cursor = [], 0
    for start, end, span, _, _ in sorted(selected, key=lambda p: p[0]):
        if cursor < start:
            text = transcript.text[cursor:start]
            spans.append(Span(text, 0, 0, [Candidate(text, 1, "asr")]))
        spans.append(replace(span, candidates=[replace(c) for c in span.candidates]))
        cursor = end
    if cursor < len(transcript.text):
        text = transcript.text[cursor:]
        spans.append(Span(text, 0, 0, [Candidate(text, 1, "asr")]))
    return FusedTranscript(spans, transcript, None)


def recognized_inventory(common, phones, config):
    """Attach genuine phones; every replaced native word also needs evidence."""
    spans, audit = [], []
    for index, span in enumerate(common.spans):
        safe = replace(span, candidates=[replace(c) for c in span.candidates])
        if span.ambiguous and span.best == span.heard:
            words = [w for w in common.base.words if span.start <= w.start and w.end <= span.end]
            local = bool(words) and all(
                _observed(
                    Span(w.text, w.start, w.end),
                    phones,
                    config.min_phone_confidence,
                    config.min_phone_coverage,
                    min_phones=1,
                )
                for w in words
            )
            audit.append(
                {
                    "span_id": index,
                    "local_phone_evidence": bool(local),
                    "word_windows": [
                        {"text": w.text, "start": w.start, "end": w.end} for w in words
                    ],
                }
            )
            if not local:
                safe = replace(safe, candidates=[safe.candidates[0]])
        spans.append(safe)
    return replace(common, spans=spans, phones=phones), audit


def select_common(common, phones, ctx, config, model, *, phone_route, **chat_options):
    if not phone_route:
        return no_phone_choice(common, ctx, model, preserve_accepted=True, **chat_options), []
    from contextvoice.phonetics import g2p, phone_distance

    recognized, audit = recognized_inventory(common, phones, config)
    result = ConstrainedSpanDecoder(
        model,
        g2p=g2p,
        distance=phone_distance,
        max_phone_distance=config.max_phone_distance,
        min_phone_confidence=config.min_phone_confidence,
        min_phone_coverage=config.min_phone_coverage,
        **chat_options,
    ).decode(recognized, ctx)
    return result, audit
