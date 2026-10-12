"""No hardware, model loading, paid calls, or external socket connections."""

import socket
import sys

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from contextvoice import llm
    from contextvoice.app import clipboard, pipeline

    original_connect = socket.socket.connect

    def denied(*args, **kwargs):
        pytest.fail("Round two crossed an unmocked IO boundary")

    def connect(sock, address):
        caller = sys._getframe(1)
        if (
            caller.f_code.co_filename == socket.__file__
            and caller.f_code.co_name == "_fallback_socketpair"
        ):
            return original_connect(sock, address)
        denied()

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(socket.socket, "sendto", denied)
    monkeypatch.setattr(llm, "chat", denied)
    monkeypatch.setattr(pipeline, "_symbol", denied)
    monkeypatch.setattr(clipboard, "_WindowsAPI", denied)
