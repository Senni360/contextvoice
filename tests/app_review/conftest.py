"""Independent application review: no hardware, models, network, or secrets."""

import io
import socket

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("Review attempted an unmocked network connection")

    monkeypatch.setattr(socket.socket, "connect", denied)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    from contextvoice import llm

    monkeypatch.setattr(llm, "chat", denied)


@pytest.fixture
def audio():
    return np.zeros(320, dtype=np.float32)


@pytest.fixture
def wav_bytes(audio):
    body = io.BytesIO()
    sf.write(body, audio, 16000, format="WAV", subtype="PCM_16")
    return body.getvalue()
