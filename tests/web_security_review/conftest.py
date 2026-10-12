"""Independent boundary fixtures: no engines, collectors, secrets, or network."""

import io
import socket
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from contextvoice.app.pipeline import PipelineOptions
from contextvoice.app.server import create_app


class BoundaryPipeline:
    def __init__(self):
        self.options = PipelineOptions(device="cpu", fusion="none")
        self.transcriptions = 0
        self.collections = 0

    def prepare_context(self, **kwargs):
        self.collections += 1
        return SimpleNamespace(terms=[]), "offline"

    def transcribe(self, *args, **kwargs):
        self.transcriptions += 1
        return SimpleNamespace(to_dict=lambda: {"plain": "offline", "text": "offline"})


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    original_connect = socket.socket.connect

    def denied(*args, **kwargs):
        raise AssertionError("Unmocked network/LLM access during independent review")

    def connect(sock, address):
        caller = sys._getframe(1)
        if (
            caller.f_code.co_filename == socket.__file__
            and caller.f_code.co_name == "_fallback_socketpair"
        ):
            return original_connect(sock, address)
        return denied()

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    from contextvoice import llm

    monkeypatch.setattr(llm, "chat", denied)


@pytest.fixture
def boundary_app(monkeypatch, tmp_path):
    from contextvoice.app import server

    assets = tmp_path / "web"
    assets.mkdir()
    (assets / "index.html").write_text("<!doctype html><title>offline</title>")
    (assets / "local.js").write_text("'use strict';")
    monkeypatch.setattr(server, "_console_directory", lambda: assets)
    pipeline = BoundaryPipeline()

    def build(**kwargs):
        return create_app(pipeline, **kwargs)

    return build, pipeline, assets


@pytest.fixture
def wav_bytes():
    output = io.BytesIO()
    sf.write(output, np.zeros(320, dtype=np.float32), 16000, format="WAV")
    return output.getvalue()
