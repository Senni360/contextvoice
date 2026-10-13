"""Lazy optional adapter to the hybrid worker's original-character-span contract."""

from __future__ import annotations

from .policy import POLICY_ID
from .stage import verify_local


def hybrid_verifier(audio, raw, ctx, local_engine):
    """Call INSIDE the hybrid factory's local_engine.session(); never call cloud.

    Rejected candidates are unresolved, not a keep-heard confidence assertion.
    The hybrid module remains optional and is imported only when explicitly used.
    """
    from contextvoice.asr.hybrid import Verification, VerifiedSpan

    result = verify_local(audio, raw, ctx, local_engine)
    spans = tuple(
        VerifiedSpan(
            start=s.start_char,
            end=s.end_char,
            heard=s.heard,
            selected=s.selected_text if s.outcome == "candidate" else None,
            resolved=s.outcome == "candidate",
        )
        for s in result.verified_spans
    )
    return Verification(spans=spans, policy=POLICY_ID)
