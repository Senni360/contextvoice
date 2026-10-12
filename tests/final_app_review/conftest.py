"""Independent offline review; only explicitly registered local mock ports may connect."""

import io
import socket
import sys

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture(autouse=True)
def boundaries(monkeypatch):
    allowed_ports = set()
    original_connect = socket.socket.connect

    def denied(*args, **kwargs):
        raise AssertionError("Final review crossed an unmocked IO/model boundary")

    def connect(sock, address):
        caller = sys._getframe(1)
        wakeup = (
            caller.f_code.co_filename == socket.__file__
            and caller.f_code.co_name == "_fallback_socketpair"
        )
        local_mock = (
            isinstance(address, tuple) and address[0] == "127.0.0.1" and address[1] in allowed_ports
        )
        if wakeup or local_mock:
            return original_connect(sock, address)
        return denied()

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket.socket, "sendto", denied)
    from contextvoice import llm
    from contextvoice.app import clipboard, pipeline

    monkeypatch.setattr(llm, "chat", denied)
    monkeypatch.setattr(pipeline, "_symbol", denied)
    monkeypatch.setattr(clipboard, "_WindowsAPI", denied)
    yield allowed_ports


@pytest.fixture
def wav_bytes():
    body = io.BytesIO()
    sf.write(body, np.zeros(320, dtype=np.float32), 16000, format="WAV")
    return body.getvalue()
