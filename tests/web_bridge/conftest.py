"""Lazy ASR fixtures: all HTTP requests stay in process, with no model or GPU access."""

import io
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from contextvoice.app.pipeline import PipelineOptions
from contextvoice.app.server import create_app
from contextvoice.types import Transcript


@pytest.fixture
def lazy_app(monkeypatch):
    state = SimpleNamespace(loads=0, calls=0)

    class ASR:
        name = "web-bridge-offline"

        def __init__(self):
            state.loads += 1

        def transcribe(self, audio, ctx=None):
            state.calls += 1
            return Transcript("offline console transcript", engine=self.name)

    module = ModuleType("web_bridge_test_asr")
    module.Engine = ASR
    monkeypatch.setitem(sys.modules, module.__name__, module)

    def build(*, warm=False, **kwargs):
        app = create_app(
            options=PipelineOptions(
                asr="web_bridge_test_asr:Engine",
                device="cpu",
                fusion="none",
                keep_model_loaded=warm,
            ),
            **kwargs,
        )
        app.state.pipeline.use_gpu_lock = False
        return app

    return build, state


@pytest.fixture
def wav_bytes():
    output = io.BytesIO()
    sf.write(output, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    return output.getvalue()


@pytest.fixture
def console_assets(monkeypatch, tmp_path):
    from contextvoice.app import server

    # Test both checkout and wheel locations without writing outside our owned paths.
    monkeypatch.setattr(server, "__file__", str(tmp_path / "src/contextvoice/app/server.py"))
    source = tmp_path / "web"
    packaged = tmp_path / "src/contextvoice/web"
    for directory, label in ((source, "checkout"), (packaged, "packaged")):
        directory.mkdir(parents=True)
        (directory / "index.html").write_text(f"<h1>{label}</h1>", encoding="utf-8")
        (directory / "console.js").write_text("console.log('offline');", encoding="utf-8")
    return source, packaged
