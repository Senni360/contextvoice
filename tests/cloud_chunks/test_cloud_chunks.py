import base64
import io
import threading
import wave
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from contextvoice import llm
from contextvoice.app.streaming import StreamingConfig, StreamingSession
from contextvoice.asr.cloud import CloudASRDisabled, CloudASRError
from contextvoice.asr.cloud_chunks import CloudChunkEngine
from contextvoice.asr.openrouter_transcribe import HintPolicy
from contextvoice.types import ContextBundle, Term


def result(text="hello world", words=None):
    if words is None:
        words = [{"word": "hello", "start": 0, "end": .2},
                 {"word": "world", "start": .3, "end": .5, "confidence": .8}]
    return SimpleNamespace(text=text, audio_metadata={"words": words, "language": "eng"},
                           cost_usd=.001, request_latency_ms=12, finish_reason="stop")


@pytest.fixture
def audio():
    return np.zeros(16000, dtype=np.float32)


def test_opt_in_no_client(monkeypatch):
    monkeypatch.setattr(httpx, "Client", lambda: pytest.fail("constructed client"))
    with pytest.raises(CloudASRDisabled):
        CloudChunkEngine()


def test_guarded_request_wave_timing_and_private_repr(monkeypatch, audio):
    calls = []
    def chat(messages, model, **kwargs):
        calls.append(kwargs)
        assert model == "elevenlabs/scribe-v2"
        part = messages[0]["content"][0]["input_audio"]
        with wave.open(io.BytesIO(base64.b64decode(part["data"]))) as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16000, 2)
        return result()
    monkeypatch.setattr(llm, "chat", chat)
    with httpx.Client() as client:
        engine = CloudChunkEngine(allow_cloud=True, http_client=client, hints=True)
        transcript = engine.transcribe(audio, ContextBundle(terms=[Term("private-hint")]))
        assert [w.end for w in transcript.words] == [.2, .5]
        assert [w.prob for w in transcript.words] == [1, .8]
        assert "hello" not in repr(transcript)
        assert "hello" not in repr(engine.last_metadata)
        assert not client.is_closed
    assert calls[0]["endpoint"] == "audio/transcriptions"
    assert calls[0]["tag"] == "s3-cloud-stream"
    assert calls[0]["transcription_options"] == {
        "response_format": "verbose_json", "timestamp_granularities": ["word"]}
    assert not engine.last_metadata["hints_sent"]


@pytest.mark.parametrize("words", [
    [{"word": "hello world", "start": -.1, "end": .5}],
    [{"word": "hello world", "start": 0, "end": 1.01}],
    [{"word": "hello world", "start": 0, "end": float("nan")}],
    [{"word": "hello world", "start": True, "end": .5}],
    [{"word": "hello world", "start": .4, "end": .2}],
    [{"word": "hello", "start": .3, "end": .5}, {"word": "world", "start": .1, "end": .2}],
    [{"word": "hello world", "start": 0, "end": .5, "confidence": 1.1}],
    [{"word": "hello", "start": 0, "end": .5}],
    ["private-invalid-value"],
])
def test_invalid_timestamps_fail_closed(monkeypatch, audio, words):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: result(words=words))
    with pytest.raises(CloudASRError) as caught:
        CloudChunkEngine(allow_cloud=True).transcribe(audio)
    assert "private" not in str(caught.value)


def test_missing_timestamps_no_fabrication(monkeypatch, audio):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: result(words=[]))
    transcript = CloudChunkEngine(allow_cloud=True).transcribe(audio)
    assert transcript.text == "hello world" and transcript.words == []
    with pytest.raises(CloudASRError, match="unavailable"):
        CloudChunkEngine(allow_cloud=True, missing_timestamps="error").transcribe(audio)


def test_sanitized_failure_and_owned_session_cleanup(monkeypatch, audio):
    clients = []
    original_client = httpx.Client
    def make_client():
        client = original_client()
        clients.append(client)
        return client
    def chat(*args, **kwargs):
        raise RuntimeError("secret-and-private-transcript")
    monkeypatch.setattr(httpx, "Client", make_client)
    monkeypatch.setattr(llm, "chat", chat)
    engine = CloudChunkEngine(allow_cloud=True)
    with pytest.raises(CloudASRError) as caught, engine.session():
        engine.transcribe(audio)
    assert str(caught.value) == "Cloud chunk guarded transcription failed"
    assert caught.value.__suppress_context__
    assert len(clients) == 1 and clients[0].is_closed
    assert engine._session_client is None


def test_nested_session_reuses_client(monkeypatch, audio):
    clients = []
    def chat(*args, **kwargs):
        clients.append(kwargs["http_client"])
        return result()
    monkeypatch.setattr(llm, "chat", chat)
    engine = CloudChunkEngine(allow_cloud=True)
    with engine.session():
        engine.transcribe(audio)
        with engine.session():
            engine.transcribe(audio)
        assert clients[0] is clients[1] and not clients[0].is_closed
    assert clients[0].is_closed


def test_ranked_supported_hint_and_request_size(monkeypatch, audio):
    requests = []
    monkeypatch.setattr(llm, "chat", lambda *a, **k: requests.append(k) or result())
    policy = HintPolicy("azure", "phraseList.phrases", "https://openrouter.ai/microsoft/mai-transcribe-2")
    engine = CloudChunkEngine(allow_cloud=True, model="microsoft/mai-transcribe-2", hints=True,
                              hint_policy=policy, max_keyterms=1, language="nl")
    engine.transcribe(audio, ContextBundle(terms=[Term("low", weight=.1), Term("high", weight=2)]))
    options = requests[0]["transcription_options"]
    assert options["language"] == "nl"
    assert options["provider"] == {"options": {"azure": {"phraseList": {"phrases": ["high"]}}}}
    with pytest.raises(ValueError, match="8500"):
        CloudChunkEngine(allow_cloud=True, max_tokens=2048, hints=True,
                         model="microsoft/mai-transcribe-2", hint_policy=policy).transcribe(
            np.zeros(90*16000, dtype=np.float32),
            ContextBundle(terms=[Term("x"*150 + str(i)) for i in range(16)]))
    assert len(requests) == 1


def test_streaming_session_real_protocol_and_cleanup(monkeypatch):
    called = threading.Event()
    def chat(*args, **kwargs):
        called.set()
        return result()
    monkeypatch.setattr(llm, "chat", chat)
    engine = CloudChunkEngine(allow_cloud=True)
    stream = StreamingSession(engine, config=StreamingConfig(chunk_s=.5))
    stream.push(np.zeros(16000, dtype=np.float32))
    assert called.wait(3)
    final = stream.stop(timeout_s=3)
    assert final.status == "complete" and final.text == "hello world"
    assert stream.wait_closed(3)
    assert engine._session_client is None


def test_cancel_during_http_keeps_client_until_worker_drains(monkeypatch):
    entered, release = threading.Event(), threading.Event()
    clients = []
    def chat(*args, **kwargs):
        clients.append(kwargs["http_client"])
        entered.set()
        assert release.wait(3)
        return result()
    monkeypatch.setattr(llm, "chat", chat)
    engine = CloudChunkEngine(allow_cloud=True)
    stream = StreamingSession(engine, config=StreamingConfig(chunk_s=.5))
    try:
        stream.push(np.zeros(16000, dtype=np.float32))
        assert entered.wait(3)
        stream.cancel()
        assert stream.snapshot().state == "cancelled"
        assert not clients[0].is_closed
        assert not stream.wait_closed(.01)
    finally:
        release.set()
        assert stream.wait_closed(3)
    assert clients[0].is_closed and not stream.snapshot().text


@pytest.mark.parametrize("audio", [np.empty(0, dtype=np.float32),
                                  np.zeros((2, 8), dtype=np.float32),
                                  np.array([float("nan")], dtype=np.float32),
                                  np.zeros(91*16000, dtype=np.float32)])
def test_invalid_or_empty_audio_never_sends(monkeypatch, audio):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("sent audio"))
    engine = CloudChunkEngine(allow_cloud=True)
    if not audio.size:
        assert engine.transcribe(audio).text == ""
    else:
        with pytest.raises(ValueError):
            engine.transcribe(audio)


@pytest.mark.parametrize("kwargs", [
    {"budget_usd": 2.01}, {"max_audio_seconds": 91}, {"timeout_s": float("nan")},
    {"max_tokens": True}, {"language": "English"}, {"tag": "private\nvalue"},
])
def test_constructor_bounds(kwargs):
    with pytest.raises(ValueError):
        CloudChunkEngine(allow_cloud=True, **kwargs)
