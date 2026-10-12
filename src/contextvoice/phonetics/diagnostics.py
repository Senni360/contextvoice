"""Reference-based measurement helpers, never used to generate candidates."""

from __future__ import annotations

import math
import unicodedata

from contextvoice.types import PhoneSeq

from .phones import phone_symbols


def phone_error_counts(reference, hypothesis, *, ignore_length: bool = False) -> dict:
    """Unit-cost token Levenshtein counts (S, D, I), divided by reference length.

    Unlike phone_distance this is ordinary PER, which can exceed one. Both
    sides use the same IPA segmentation. Tied paths prefer substitutions.
    ignore_length removes only IPA length marks, not vowel/accent differences.
    """
    ref, hyp = phone_symbols(reference), phone_symbols(hypothesis)
    if ignore_length:
        ref = tuple(p.replace("ː", "").replace("ˑ", "") for p in ref)
        hyp = tuple(p.replace("ː", "").replace("ˑ", "") for p in hyp)
    # Each cell is (edit count, substitutions, deletions, insertions).
    row = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, expected in enumerate(ref, 1):
        current = [(i, 0, i, 0)]
        for j, heard in enumerate(hyp, 1):
            cost, substitutions, deletions, insertions = row[j - 1]
            different = expected != heard
            diagonal = (cost + different, substitutions + different, deletions, insertions)
            cost, substitutions, deletions, insertions = row[j]
            deletion = (cost + 1, substitutions, deletions + 1, insertions)
            cost, substitutions, deletions, insertions = current[j - 1]
            insertion = (cost + 1, substitutions, deletions, insertions + 1)
            current.append(min((diagonal, deletion, insertion), key=lambda item: item[0]))
        row = current
    edits, substitutions, deletions, insertions = row[-1]
    return {
        "reference_phones": len(ref),
        "hypothesis_phones": len(hyp),
        "edits": edits,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "per": edits / len(ref) if ref else (0.0 if not hyp else None),
    }


def timing_sanity(sequence: PhoneSeq, duration: float) -> dict:
    """Check CTC frame runs; these checks do not establish alignment accuracy."""
    if not math.isfinite(duration) or duration < 0:
        raise ValueError("duration must be finite and nonnegative")
    errors, widths = [], []
    previous_end = 0.0
    for index, phone in enumerate(sequence.phones):
        if not all(math.isfinite(v) for v in (phone.start, phone.end, phone.prob)):
            errors.append({"index": index, "reason": "nonfinite"})
            continue
        if not 0 <= phone.start < phone.end <= duration + 1e-6:
            errors.append({"index": index, "reason": "bounds"})
        if phone.start < previous_end - 1e-6:
            errors.append({"index": index, "reason": "overlap_or_reordering"})
        if not 0 <= phone.prob <= 1:
            errors.append({"index": index, "reason": "probability"})
        if not phone.symbol or all(unicodedata.category(c).startswith("Z") for c in phone.symbol):
            errors.append({"index": index, "reason": "empty_symbol"})
        widths.append(phone.end - phone.start)
        previous_end = phone.end
    return {
        "valid": not errors,
        "errors": errors,
        "phone_count": len(sequence.phones),
        "first_start_s": sequence.phones[0].start if sequence.phones else None,
        "last_end_s": sequence.phones[-1].end if sequence.phones else None,
        "min_run_s": min(widths) if widths else None,
        "max_run_s": max(widths) if widths else None,
        "nonblank_coverage": sum(widths) / duration if duration else 0.0,
    }
