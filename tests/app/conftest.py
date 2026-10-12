from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf

from contextvoice.app.pipeline import Pipeline
from contextvoice.types import ContextBundle, Transcript, WordHyp


class FakeASR:
    name = "offline-test"

    def __init__(self):
        self.calls = []

    def transcribe(self, audio, ctx=None):
        self.calls.append((audio, ctx))
        return Transcript("rename use state", [WordHyp("rename", 0, 0.2, 1)], self.name)


@pytest.fixture
def asr():
    return FakeASR()


@pytest.fixture
def pipeline(asr):
    return Pipeline(asr, use_gpu_lock=False, auto_context=False)


@pytest.fixture
def context():
    from contextvoice.types import Term

    return ContextBundle(terms=[Term("useState", ["use state"], kind="identifier")])


@pytest.fixture
def audio():
    return np.zeros(1600, dtype=np.float32)


@pytest.fixture
def wav_bytes(audio):
    output = io.BytesIO()
    sf.write(output, audio, 16000, format="WAV")
    return output.getvalue()
