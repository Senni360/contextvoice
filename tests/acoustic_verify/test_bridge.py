import numpy as np

from contextvoice.acoustic_verify.bridge import hybrid_verifier
from contextvoice.acoustic_verify.policy import VerifiedSpan
from contextvoice.acoustic_verify.stage import VerificationResult
from contextvoice.types import ContextBundle, Term, Transcript


def test_bridge_adapts_only_accepted_candidates_to_resolved_and_uses_explicit_policy(monkeypatch):
    from contextvoice.acoustic_verify import bridge
    from contextvoice.asr.hybrid import Verification

    result = VerificationResult(
        "NITE mystery",
        "applied",
        (
            VerifiedSpan(0, 5, "night", "NITE", "candidate", -1),
            VerifiedSpan(6, 13, "mystery", "mystery", "unresolved", -3),
        ),
    )
    monkeypatch.setattr(bridge, "verify_local", lambda *a, **k: result)
    verification = hybrid_verifier(
        np.zeros(1600), Transcript("night mystery"), ContextBundle([Term("NITE")]), object()
    )
    assert isinstance(verification, Verification)
    assert verification.policy == "s2-acoustic-v1"
    assert verification.spans[0].selected == "NITE" and verification.spans[0].resolved
    assert verification.spans[1].selected is None and not verification.spans[1].resolved
