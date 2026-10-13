from types import SimpleNamespace

import numpy as np

from contextvoice.acoustic_verify.policy import AcousticResult, VerifiedSpan, validated_accepted
from contextvoice.acoustic_verify.stage import verify_local
from contextvoice.types import ContextBundle, Term, Transcript


def test_stage_exposes_frozen_candidate_without_probability_and_preserves_offsets(monkeypatch):
    from contextvoice.acoustic_verify import stage

    result = AcousticResult(
        "night",
        [{"start": 0, "end": 5, "candidate": "NITE"}],
        [VerifiedSpan(0, 5, "night", "NITE", "candidate", -1)],
        {"scoring": 20},
    )
    engine = SimpleNamespace(_ensure_backend=lambda: object())
    monkeypatch.setattr(stage, "verify", lambda *a, **k: result)
    out = verify_local(np.zeros(1600), Transcript("night"), ContextBundle(), engine)
    assert out.text == "NITE" and out.status == "applied"
    assert out.confidence is None and out.policy_id == "s2-acoustic-v1"
    assert out.verified_spans[0].heard == "night"
    assert out.timings_ms["scoring"] == 20


def test_unknown_resolver_edit_is_preserved_instead_of_overridden(monkeypatch):
    from contextvoice.acoustic_verify import stage

    monkeypatch.setattr(stage, "verify", lambda *a, **k: AcousticResult("night", [], []))
    out = verify_local(
        np.zeros(1600),
        Transcript("night"),
        None,
        SimpleNamespace(_ensure_backend=lambda: object()),
        local_text="custom text",
    )
    assert out.text == "custom text" and out.status.startswith("fallback:")
    assert not out.verified_spans


def test_overlong_audio_skips_model_and_retains_previous_text():
    out = verify_local(np.zeros(480001), Transcript("heard"), None, object(), local_text="existing")
    assert out.text == "existing" and out.status == "unsupported:audio_over_30s"


def test_model_failure_redacted_and_retains_previous_result():
    def fail():
        raise RuntimeError("secret model failure payload")

    out = verify_local(
        np.zeros(1600),
        Transcript("heard"),
        None,
        SimpleNamespace(_ensure_backend=fail),
        local_text="existing",
    )
    assert out.text == "existing" and out.status == "fallback:acoustic_error"
    assert "secret" not in repr(out)


def test_cpu_and_different_model_remain_unchanged():
    for engine in (SimpleNamespace(effective_device="cpu"), SimpleNamespace(model="tiny.en")):
        out = verify_local(np.zeros(1600), Transcript("heard"), None, engine)
        assert out.text == "heard" and out.status.startswith("unsupported:")


def test_stale_partial_and_noncontext_records_cannot_veto_routing():
    raw = Transcript("night controls")
    ctx = ContextBundle([Term("NITE")])
    candidates = [
        VerifiedSpan(0, 5, "night", "NITE", "candidate", -1),
        VerifiedSpan(6, 14, "controls", "NITE", "unresolved", -1),
        VerifiedSpan(0, 4, "night", "NITE", "candidate", -1),
        VerifiedSpan(0, 5, "night", "invented", "candidate", -1),
    ]
    assert validated_accepted(raw, ctx, candidates) == candidates[:1]
