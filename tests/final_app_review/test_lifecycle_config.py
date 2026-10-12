"""Fresh lifecycle fakes; no microphone, OS clipboard, real model or GPU access."""

import sys
import threading
from types import ModuleType

import numpy as np
import pytest
from fastapi.testclient import TestClient

from contextvoice.app import desktop
from contextvoice.app import pipeline as pipeline_module
from contextvoice.app.pipeline import Pipeline, PipelineError, PipelineOptions, create_pipeline
from contextvoice.app.server import create_app
from contextvoice.app.worker import PipelineWorker
from contextvoice.types import ContextBundle, PhoneSeq, Transcript


@pytest.mark.xfail(
    strict=True, reason="F1: failing owned ASR close prevents owned phonetic cleanup"
)
def test_close_attempts_every_owned_engine_when_first_native_close_fails(monkeypatch):
    events = []

    class ASR:
        def __init__(self, device):
            events.append(("asr-load", threading.get_ident()))

        def transcribe(self, audio, ctx=None):
            return Transcript("offline")

        def close(self):
            events.append(("asr-close", threading.get_ident()))
            raise RuntimeError("independent native shutdown failure")

    class Phonetic:
        def __init__(self, device):
            self.resource = object()
            events.append(("phonetic-load", threading.get_ident()))

        def recognize(self, audio):
            return PhoneSeq()

        def close(self):
            self.resource = None
            events.append(("phonetic-close", threading.get_ident()))

    monkeypatch.setattr(
        pipeline_module, "_symbol", lambda targets: ASR if targets == ["fake:ASR"] else Phonetic
    )
    pipeline = create_pipeline(
        PipelineOptions(asr="fake:ASR", phonetic="fake:Phonetic", device="cpu", fusion="none")
    )
    worker = PipelineWorker(pipeline)
    try:
        worker.call("transcribe", np.zeros(320, dtype=np.float32))
        with pytest.raises(RuntimeError, match="native shutdown failure"):
            worker.close()
        assert worker.residency["state"] == "closed"
        with pytest.raises(PipelineError, match="closed"):
            worker.call("prepare_context")
        assert not any(thread.is_alive() for thread in worker._executor._threads)
        assert [name for name, _ in events].count("phonetic-close") == 1
        assert pipeline.phonetic.instance is None
        assert len({owner for _, owner in events}) == 1
    finally:
        # Fakes only: detach resources that production failed to close. No native IO.
        pipeline.asr.instance = None
        pipeline.phonetic.instance = None
        worker._executor.shutdown(wait=True)


@pytest.mark.xfail(strict=True, reason="F2: non-finite max duration is accepted and bypasses cap")
@pytest.mark.parametrize("seconds", [float("nan"), float("inf")])
def test_server_duration_config_rejects_non_finite_values(seconds):
    pipeline = Pipeline(
        object(),
        options=PipelineOptions(device="cpu", fusion="none"),
        collector=lambda **kwargs: ContextBundle(),
    )
    app = None
    try:
        with pytest.raises(ValueError, match="finite|positive"):
            app = create_app(pipeline, max_duration_seconds=seconds)
    finally:
        if app is not None:
            app.state.worker.close()


@pytest.mark.xfail(
    strict=True, reason="F2: CLI accepts a non-finite recording cap and starts server"
)
@pytest.mark.parametrize("seconds", ["nan", "inf"])
def test_cli_invalid_duration_fails_before_starting_listener(monkeypatch, seconds):
    import uvicorn

    from contextvoice.cli import app

    launched = []

    def run(application, **kwargs):
        launched.append(application)
        # This is a fake listener. Close the genuine, still-lazy application worker.
        application.state.worker.close()

    monkeypatch.setattr(uvicorn, "run", run)
    result = app(["serve", "--device", "cpu", "--max-seconds", seconds])
    assert result == 2
    assert launched == []


@pytest.mark.xfail(strict=True, reason="F2: NaN duration admits a 61-second clip")
def test_nan_config_cannot_silently_admit_audio_beyond_default_cap():
    import io

    import soundfile as sf

    calls = []

    class ASR:
        def transcribe(self, audio, ctx=None):
            calls.append(len(audio))
            return Transcript("offline long clip")

    body = io.BytesIO()
    sf.write(body, np.zeros(61 * 16000, dtype=np.float32), 16000, format="WAV")
    pipeline = Pipeline(ASR(), options=PipelineOptions(device="cpu", fusion="none"))
    try:
        app = create_app(pipeline, max_duration_seconds=float("nan"))
    except ValueError:
        return  # Correct fail-closed config rejection also satisfies this contract.
    with TestClient(app) as client:
        response = client.post(
            "/transcribe", content=body.getvalue(), headers={"Content-Type": "audio/wav"}
        )
        assert client.get("/health").json()["busy"] is False
        assert response.status_code != 200, f"Accepted {calls} samples with a NaN cap"
        assert calls == []


@pytest.mark.parametrize("output", ["plain", "annotated"])
@pytest.mark.parametrize(
    "payload", [None, [], "PRIVATE-JSON", {"text": 10}, {"text": None}, {"other": "value"}]
)
def test_remote_invalid_json_cannot_become_deliverable_text(monkeypatch, payload, output):
    import httpx

    response = httpx.Response(200, content="null", headers={"Content-Type": "application/json"})
    monkeypatch.setattr(response, "json", lambda: payload)
    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: response)
    client = desktop.RemoteTranscriber("http://127.0.0.1:8765", output=output)
    with pytest.raises(PipelineError, match="invalid JSON|output field"):
        client(np.zeros(320, dtype=np.float32), 16000)


def test_remote_malformed_json_is_safe_and_redirects_are_disabled(monkeypatch):
    import httpx

    calls = []

    def post(*args, **kwargs):
        calls.append(kwargs)
        return httpx.Response(
            200, content='{"text":"PRIVATE-JSON"', headers={"Content-Type": "application/json"}
        )

    monkeypatch.setattr(httpx, "post", post)
    client = desktop.RemoteTranscriber("http://127.0.0.1:8765")
    with pytest.raises(PipelineError, match="invalid JSON"):
        client(np.zeros(320, dtype=np.float32), 16000)
    assert calls[0]["follow_redirects"] is False


@pytest.mark.parametrize("operation", ["start", "stop"])
def test_microphone_stream_failure_still_closes_fake_native_handle(monkeypatch, operation):
    events = []

    class Stream:
        def __init__(self, **kwargs):
            events.append("construct")

        def start(self):
            events.append("start")
            if operation == "start":
                raise RuntimeError("fake start failure")

        def stop(self):
            events.append("stop")
            if operation == "stop":
                raise RuntimeError("fake stop failure")

        def close(self):
            events.append("close")

    module = ModuleType("sounddevice")
    module.InputStream = Stream
    monkeypatch.setitem(sys.modules, "sounddevice", module)
    recorder = desktop.MicrophoneRecorder()
    with pytest.raises(RuntimeError, match=f"fake {operation} failure"):
        recorder.start()
        recorder.stop()
    assert events.count("close") == 1
    assert recorder.stream is None
    recorder.close()
    assert events.count("close") == 1


def test_default_duration_limit_is_enforced_without_loading_fake_asr():
    import io

    import soundfile as sf

    class ASR:
        def transcribe(self, *args):
            pytest.fail("Duration rejection must happen before inference")

    body = io.BytesIO()
    sf.write(body, np.zeros(61 * 16000, dtype=np.float32), 16000, format="WAV")
    pipeline = Pipeline(ASR(), options=PipelineOptions(device="cpu", fusion="none"))
    with TestClient(create_app(pipeline)) as client:
        response = client.post(
            "/transcribe", content=body.getvalue(), headers={"Content-Type": "audio/wav"}
        )
        assert response.status_code == 422
        assert "duration limit" in response.json()["detail"]
        assert client.get("/health").json()["busy"] is False
