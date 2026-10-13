"""Borrowing/fallback contracts for the optional live adapter, without GPU."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

import contextvoice.context.audio_verify_adapter as adapter
from contextvoice.acoustic_verify.policy import AcousticResult, VerifiedSpan
from contextvoice.context.audio_verify_adapter import AudioUnionVerifier, PhoneWindowProposer
from contextvoice.types import ContextBundle, Term, Transcript

GATE = {
    "sources": ["phone", "audio"],
    "max_spans": 12,
    "top_k": 3,
    "max_probability": 0.7,
    "min_audio_cosine": 0.75,
}


class Retriever:
    def __init__(self):
        self.calls = 0
        self.closed = False

    def propose(self, audio, raw, ctx):
        self.calls += 1
        return [
            {
                "start": 0,
                "end": 5,
                "heard": "night",
                "candidate": "NITE",
                "generators": ["broad"],
                "similarity": 0.9,
                "phone_distance": 0,
                "weight": 1,
            }
        ]

    def close(self):
        self.closed = True


class Engine:
    effective_device = "cuda"
    model = "large-v3-turbo"

    def __init__(self):
        self.active = False

    @contextmanager
    def session(self):
        assert not self.active
        self.active = True
        try:
            yield self
        finally:
            self.active = False

    def _ensure_backend(self):
        assert self.active
        return SimpleNamespace(model=SimpleNamespace(compute_type="float16"))


def test_selector_borrow_is_inside_session_and_release_precedes_return(monkeypatch):
    engine = Engine()
    retriever = Retriever()
    verifier = AudioUnionVerifier(gate=GATE, retriever=retriever)
    raw = Transcript("night objects")
    ctx = ContextBundle([Term("NITE")])

    def verify(audio, tr, context, backend, *, proposed):
        assert engine.active and retriever.calls == 1
        return AcousticResult(
            tr.text, proposed, [VerifiedSpan(0, 5, "night", "NITE", "candidate", 0)]
        )

    monkeypatch.setattr(adapter, "verify", verify)
    result = verifier.verify_local(np.zeros(16000, dtype=np.float32), raw, ctx, engine)
    assert result.text == "NITE objects" and result.status == "applied"
    assert not engine.active and result.confidence is None
    verifier.close()
    assert retriever.closed


def test_unsupported_inputs_do_not_load_audio_model():
    retriever = Retriever()
    verifier = AudioUnionVerifier(gate=GATE, retriever=retriever)
    raw = Transcript("night objects")
    result = verifier.verify_local(np.zeros(1), raw, ContextBundle(), Engine())
    assert result.text == raw.text and retriever.calls == 0
    engine = Engine()
    engine.model = "different"
    result = verifier.verify_local(np.zeros(1), raw, ContextBundle([Term("NITE")]), engine)
    assert result.status.startswith("unsupported:") and retriever.calls == 0


def test_scoring_failure_retains_local_output_and_releases_gpu(monkeypatch):
    engine = Engine()
    retriever = Retriever()
    verifier = AudioUnionVerifier(gate=GATE, retriever=retriever)

    def bad(*args, **kwargs):
        raise RuntimeError("private model details")

    monkeypatch.setattr(adapter, "verify", bad)
    result = verifier.verify_local(
        np.zeros(1), Transcript("night"), ContextBundle([Term("NITE")]), engine, local_text="NITE"
    )
    assert result.text == "NITE" and result.status == "fallback:union_error"
    assert not engine.active and "private" not in str(result)


def test_requires_explicit_measured_gate():
    with pytest.raises(ValueError):
        AudioUnionVerifier(gate={})
    with pytest.raises(ValueError):
        AudioUnionVerifier(gate={**GATE, "top_k": 1})


def test_phone_only_arm_does_not_construct_a_gpu_retriever():
    verifier = AudioUnionVerifier(gate={**GATE, "sources": ["phone"]})
    assert isinstance(verifier.retriever, PhoneWindowProposer)
    verifier.close()
