"""Fixed experimental crop routing after frozen acoustic compatibility decisions.

Use original text and saved raw word times. This is a separate span-upload
experiment; it does not alter the hybrid worker's whole-cloud DEV-frozen policy.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from contextvoice.fusion.code_suggestions import suggest
from contextvoice.fusion.suggestions import _SYNTAX

from .policy import validated_accepted

_PUNCT = ".,!?;:\"'()[]{}"


@dataclass(frozen=True)
class UncertainCrop:
    start_char: int
    end_char: int
    heard: str
    start_s: float
    end_s: float
    reasons: tuple[str, ...]


def word_positions(raw):
    cursor, out = 0, []
    for word in raw.words:
        text = word.text.strip()
        start = raw.text.find(text, cursor) if text else -1
        if start < 0:
            # A stale/unmappable word cannot supply a safe audio crop.
            continue
        cursor = start + len(text)
        left = len(text) - len(text.lstrip(_PUNCT))
        right = len(text.rstrip(_PUNCT))
        if left < right and math.isfinite(word.start) and math.isfinite(word.end):
            out.append((start + left, start + right, word))
    return out


def uncertain_crops(raw, ctx, verified_spans, duration):
    """Fixed .75 candidate / .35 content-word gate, no labels or fitted parameters."""
    accepted = validated_accepted(raw, ctx, verified_spans)
    covered = lambda a, b: any(s.start_char <= a and b <= s.end_char for s in accepted)
    ranges = []
    offset = 0
    for span in suggest(raw, ctx).spans:
        end = offset + len(span.heard)
        if any(c.score >= 0.75 for c in span.candidates[1:]) and not covered(offset, end):
            ranges.append((offset, end, "context_candidate"))
        offset = end
    words = word_positions(raw)
    for start, end, word in words:
        clean = raw.text[start:end].casefold()
        if (
            len(clean) >= 3
            and clean not in _SYNTAX
            and math.isfinite(word.prob)
            and 0 <= word.prob < 0.35
            and not covered(start, end)
        ):
            ranges.append((start, end, "low_word_confidence"))
    # Never let a rejected wider proposal overwrite a previously accepted span.
    pieces = []
    for a, b, reason in ranges:
        fragments = [(a, b)]
        for s in accepted:
            next_fragments = []
            for low, high in fragments:
                if s.end_char <= low or high <= s.start_char:
                    next_fragments.append((low, high))
                else:
                    if low < s.start_char:
                        next_fragments.append((low, s.start_char))
                    if s.end_char < high:
                        next_fragments.append((s.end_char, high))
            fragments = next_fragments
        for low, high in fragments:
            if re.search(r"\w", raw.text[low:high]):
                pieces.append((low, high, {reason}))
    merged = []
    for low, high, reasons in sorted(pieces):
        if merged and (low <= merged[-1][1] or raw.text[merged[-1][1] : low].isspace()):
            merged[-1][1] = max(high, merged[-1][1])
            merged[-1][2].update(reasons)
        else:
            merged.append([low, high, reasons])
    result = []
    for low, high, reasons in merged:
        matched = [w for start, end, w in words if start < high and low < end]
        if not matched:
            continue
        start_s, end_s = max(0, matched[0].start - 0.12), min(duration, matched[-1].end + 0.12)
        if start_s < end_s:
            result.append(
                UncertainCrop(low, high, raw.text[low:high], start_s, end_s, tuple(sorted(reasons)))
            )
    return result


def crop_spelling(cloud_text, ctx):
    """Accept a complete context spelling only; preserve all other local words.

    No partial transcript alignment, reference-selected candidates, insertion,
    deletion, or arbitrary crop prose is allowed in this experimental merge.
    """
    text = cloud_text.strip().strip(_PUNCT)
    return text if any(text == t.text for t in ctx.terms) else None
