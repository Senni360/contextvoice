"""Independent application review: no hardware, models, network, or secrets."""

import importlib
import io
import os
import socket
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    original_connect = socket.socket.connect

    def denied(*args, **kwargs):
        raise AssertionError("Review attempted an unmocked network connection")

    def connect(sock, address):
        # Windows asyncio implements its private wakeup socketpair over loopback.
        # Allow precisely that stdlib caller, never ordinary loopback HTTP/model IO.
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
def audio():
    return np.zeros(320, dtype=np.float32)


@pytest.fixture
def wav_bytes(audio):
    body = io.BytesIO()
    sf.write(body, audio, 16000, format="WAV", subtype="PCM_16")
    return body.getvalue()


@pytest.fixture
def app_under_review(monkeypatch):
    """Optional read-only candidate; PYTHONPATH/shared contracts remain our own.

    Once merged, omit the variable to exercise this worktree's implementation.
    No branch source is copied or edited, and bytecode generation is disabled.
    """
    root = os.environ.get("CONTEXTVOICE_REVIEW_APP_ROOT") or os.environ.get(
        "CONTEXTVOICE_REVIEW_POLISH_ROOT"
    )
    package_name = "contextvoice.app"
    if root:
        package_name = "contextvoice.app_review_polish"
        package = ModuleType(package_name)
        package.__path__ = [str(Path(root) / "src" / "contextvoice" / "app")]
        monkeypatch.setitem(sys.modules, package_name, package)
    try:
        modules = SimpleNamespace(
            **{
                name: importlib.import_module(f"{package_name}.{name}")
                for name in ("pipeline", "desktop", "server", "worker", "clipboard")
            }
        )
        if "asr_hints" not in modules.pipeline.PipelineOptions.__dataclass_fields__:
            pytest.skip(
                "Polish not merged: set CONTEXTVOICE_REVIEW_POLISH_ROOT for explicit read-only branch review"
            )
        yield modules
    finally:
        if root:
            for name in list(sys.modules):
                if name.startswith(package_name + "."):
                    del sys.modules[name]
