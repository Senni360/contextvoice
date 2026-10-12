"""Whisper confidence validation also preserves native backend cleanup."""

from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.asr import WhisperEngine


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf"), -float("inf")])
def test_invalid_probability_closes_stream_and_releases_backend_under_lock(
    monkeypatch, probability
):
    state = {"locked": False, "closed": False, "destroyed": False}

    @contextmanager
    def guard(**kwargs):
        state["locked"] = True
        try:
            yield
        finally:
            assert state["closed"] and state["destroyed"]
            state["locked"] = False

    class Backend:
        def transcribe(self, *args, **kwargs):
            def segments():
                try:
                    yield NS(
                        text="hello",
                        words=[NS(word=" hello", start=0, end=0.1, probability=probability)],
                        owner=self,
                    )
                finally:
                    assert state["locked"]
                    state["closed"] = True

            return segments(), NS(owner=self)

        def __del__(self):
            assert state["locked"]
            state["destroyed"] = True

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = WhisperEngine(device="cuda", backend_factory=lambda *a, **k: Backend())
    with pytest.raises(
        ValueError, match="probability must be finite and between 0 and 1"
    ) as caught:
        engine.transcribe(np.zeros(1600, np.float32))
    assert caught.value is not None and not engine.loaded
    assert not state["locked"]


@pytest.mark.parametrize("probability", [0, 1, np.float32(0.42)])
def test_valid_probability_keeps_original_confidence(probability):
    def transcribe(*args, **kwargs):
        word = NS(word=" hello", start=0, end=0.1, probability=probability)
        return iter([NS(text="hello", words=[word])]), NS()

    engine = WhisperEngine(device="cpu", backend_factory=lambda *a, **k: NS(transcribe=transcribe))
    result = engine.transcribe(np.zeros(1600, np.float32))
    assert result.words[0].prob == float(probability)
    assert result.nbest == [] and result.words[0].alternatives == []
