"""Offline contract and GPU-lifetime tests using public-API-shaped backends."""

import math
from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.asr import ParakeetEngine, WhisperEngine
from contextvoice.asr.parakeet import timestamped_words
from contextvoice.asr.whisper import context_hints
from contextvoice.types import ContextBundle, Term, Transcript


@pytest.fixture
def audio():
    return np.zeros(16000, dtype=np.float32)


class WhisperFake:
    def __init__(self, **options):
        self.options = options

    def transcribe(self, waveform, **options):
        self.options.update(options)
        assert waveform.dtype == np.float32 and waveform.flags.c_contiguous

        def segments():
            yield NS(
                text=" Rename useState.",
                words=[
                    NS(word=" Rename", start=0.1, end=0.4, probability=0.87),
                    NS(word=" useState.", start=0.4, end=0.9, probability=0.42),
                ],
            )

        return segments(), NS(language="en")


class ParakeetFake:
    def __init__(self, result=None):
        self.calls = []
        self.timestamps_requested = False
        self.result = result or NS(
            text="Rename useState.",
            tokens=[" Rename", " use", "State", "."],
            timestamps=[0.1, 0.4, 0.5, 0.8],
            logprobs=[math.log(0.9), math.log(0.8), math.log(0.4), math.log(0.8)],
        )

    def with_timestamps(self):
        self.timestamps_requested = True
        return self

    def recognize(self, waveform, **options):
        self.calls.append((len(waveform), options))
        return self.result


def test_whisper_lazy_context_and_actual_probabilities(audio, tmp_path):
    calls = []
    fake = WhisperFake()

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return fake

    engine = WhisperEngine(device="cpu", backend_factory=factory, model_dir=tmp_path / "models")
    assert not engine.loaded and not calls
    ctx = ContextBundle(terms=[Term("useState", weight=0.9)], summary="React hooks")
    result = engine.transcribe(audio, ctx)
    assert isinstance(result, Transcript)
    assert result.text == "Rename useState."
    assert result.engine == "whisper" and result.latency_ms > 0
    assert result.words[1].prob == 0.42
    assert result.words[1].start == 0.4 and result.words[1].end == 0.9
    assert result.nbest == [] and result.words[1].alternatives == []
    assert fake.options["initial_prompt"] == "React hooks useState"
    assert fake.options["hotwords"] == "useState"
    assert fake.options["word_timestamps"] is True
    assert calls[0][0] == ("large-v3-turbo",)
    assert "D:" in calls[0][1]["download_root"]
    engine.transcribe(audio)
    assert len(calls) == 1
    assert fake.options["hotwords"] is None
    engine.close()
    assert not engine.loaded


def test_context_hints_bound_weight_and_dedup():
    ctx = ContextBundle(terms=[Term("low", weight=0.1), Term("high", weight=2), Term("high")])
    assert context_hints(ctx, 1) == ("high", "high")
    assert context_hints(ctx, 3) == ("high, low", "high, low")
    assert context_hints(None) == (None, None)
    assert context_hints(ContextBundle()) == (None, None)
    huge = ContextBundle(terms=[Term("x" * 10000)], summary="s" * 10000)
    prompt, hotwords = context_hints(huge)
    assert len(prompt) <= 2000 and hotwords is None  # Never cut an oversized identifier.


def test_whisper_reuses_prefetched_model_without_second_download(audio, tmp_path):
    local = tmp_path / "large-v3-turbo"
    local.mkdir()
    (local / "model.bin").write_bytes(b"offline fake model")
    called = []

    def factory(model, **kwargs):
        called.append(model)
        return WhisperFake()

    engine = WhisperEngine(device="cpu", model_dir=tmp_path, backend_factory=factory)
    engine.transcribe(audio)
    assert called == [str(local)]


def test_parakeet_real_token_scores_and_inferred_ends(audio):
    fake = ParakeetFake()
    options = {}

    def factory(*args, **kwargs):
        options.update(kwargs)
        assert args == ("nemo-parakeet-tdt-0.6b-v3",)
        return fake

    engine = ParakeetEngine(device="cpu", backend_factory=factory)
    result = engine.transcribe(audio)
    assert fake.timestamps_requested
    assert fake.calls == [(16000, {"sample_rate": 16000})]
    assert options["providers"] == ["CPUExecutionProvider"]
    assert "D:" in options["path"]
    assert result.text == "Rename useState." and result.engine == "parakeet"
    assert [w.text for w in result.words] == ["Rename", "useState."]
    assert result.words[0].prob == pytest.approx(0.9)
    assert result.words[1].prob == pytest.approx((0.8 * 0.4 * 0.8) ** (1 / 3))
    assert result.words[0].end == 0.4 and result.words[1].end == 1.0
    assert result.nbest == []


def test_parakeet_no_fake_context_bias(audio):
    fake = ParakeetFake()
    engine = ParakeetEngine(device="cpu", backend_factory=lambda *a, **kw: fake)
    with pytest.warns(RuntimeWarning, match="ctx is ignored"):
        engine.transcribe(audio, ContextBundle(terms=[Term("zod")]))
    assert fake.calls[0][1] == {"sample_rate": 16000}
    assert not engine.supports_context


def test_parakeet_chunk_offsets():
    fake = ParakeetFake(NS(text="Hello", tokens=[" Hello"], timestamps=[0.1], logprobs=None))
    engine = ParakeetEngine(device="cpu", chunk_seconds=1, backend_factory=lambda *a, **kw: fake)
    result = engine.transcribe(np.zeros(36000, np.float32))
    assert [c[0] for c in fake.calls] == [16000, 16000, 4000]
    assert result.text == "Hello Hello Hello"
    assert [w.start for w in result.words] == [0.1, 1.1, 2.1]
    assert [w.end for w in result.words] == [1.0, 2.0, 2.25]
    assert all(w.prob == 1.0 for w in result.words)


def test_parakeet_sentencepiece_and_punctuation():
    result = NS(
        tokens=["\u2581hello", ",", "\u2581world", "!"],
        timestamps=[0.0, 0.1, 0.3, 0.4],
        logprobs=[0.0] * 4,
    )
    words = timestamped_words(result, 0.5)
    assert [w.text for w in words] == ["hello,", "world!"]
    assert words[0].end == 0.3 and words[1].end == 0.5


@pytest.mark.parametrize(
    "result",
    [
        NS(text="hello"),
        NS(text="hello", tokens=["hello"]),
        NS(text="hello", tokens=None, timestamps=None),
    ],
)
def test_missing_alignment_stays_text_only(result):
    assert timestamped_words(result, 1.0) == []


@pytest.mark.parametrize(
    "timestamps,logprobs",
    [
        ([0.1], [0, 0]),
        ([0.3, 0.1], [0, 0]),
        ([0.1, float("nan")], [0, 0]),
        ([0.1, 0.2], [0, 1]),
        ([0.1, 0.2], [0, float("nan")]),
    ],
)
def test_bad_token_metadata_is_not_silently_truncated(timestamps, logprobs):
    with pytest.raises(ValueError):
        timestamped_words(
            NS(tokens=[" hello", " world"], timestamps=timestamps, logprobs=logprobs), 1.0
        )


def test_text_only_old_backend(audio):
    fake = NS(recognize=lambda *a, **kw: "hello")
    engine = ParakeetEngine(device="cpu", backend_factory=lambda *a, **kw: fake)
    with pytest.warns(RuntimeWarning, match="no timestamps"):
        result = engine.transcribe(audio)
    assert result.text == "hello" and result.words == []


@pytest.mark.parametrize("engine_cls", [WhisperEngine, ParakeetEngine])
def test_empty_does_not_load(engine_cls):
    engine = engine_cls(backend_factory=lambda *a, **kw: pytest.fail("must not load"))
    assert engine.transcribe(np.array([], dtype=np.float32)).text == ""
    assert not engine.loaded


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((2, 2), np.float32),
        np.array([0], np.int16),
        np.array([np.nan], np.float32),
        np.array([np.inf], np.float32),
    ],
)
@pytest.mark.parametrize("engine_cls", [WhisperEngine, ParakeetEngine])
def test_bad_audio_rejected(engine_cls, bad):
    with pytest.raises(ValueError):
        engine_cls().transcribe(bad)


@pytest.mark.parametrize(
    "engine_cls,fake_cls", [(WhisperEngine, WhisperFake), (ParakeetEngine, ParakeetFake)]
)
def test_gpu_lock_covers_load_inference_and_destruction(monkeypatch, audio, engine_cls, fake_cls):
    lock = {"depth": 0, "loads": 0, "destroyed": 0}

    @contextmanager
    def guard(timeout=-1):
        lock["depth"] += 1
        try:
            yield
        finally:
            lock["depth"] -= 1

    class Fake(fake_cls):
        def __init__(self):
            assert lock["depth"] > 0
            lock["loads"] += 1
            super().__init__()

        def transcribe(self, *a, **kw):
            assert lock["depth"] > 0
            segments, info = super().transcribe(*a, **kw)

            def checked():
                for segment in segments:
                    assert lock["depth"] > 0
                    yield segment

            return checked(), info

        def recognize(self, *a, **kw):
            assert lock["depth"] > 0
            return super().recognize(*a, **kw)

        def __del__(self):
            assert lock["depth"] > 0
            lock["destroyed"] += 1

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = engine_cls(device="cuda", backend_factory=lambda *a, **kw: Fake())
    engine.transcribe(audio)
    assert not engine.loaded and lock["destroyed"] == 1
    with engine.session():
        with engine.session():
            engine.transcribe(audio)
        engine.transcribe(audio)
        assert engine.loaded and lock["loads"] == 2
    assert not engine.loaded and lock["destroyed"] == 2 and lock["depth"] == 0


def test_failure_releases_gpu(monkeypatch, audio):
    @contextmanager
    def guard(timeout=-1):
        yield

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    fake = NS(transcribe=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("backend failed")))
    engine = WhisperEngine(backend_factory=lambda *a, **kw: fake)
    with pytest.raises(RuntimeError, match="backend failed"):
        engine.transcribe(audio)
    assert not engine.loaded


def test_backend_exception_traceback_does_not_keep_gpu_model(monkeypatch, audio):
    state = {"locked": False, "released": False}

    @contextmanager
    def guard(timeout=-1):
        state["locked"] = True
        try:
            yield
        finally:
            state["locked"] = False

    class FailedBackend:
        def transcribe(self, *a, **kw):
            raise RuntimeError("failed model")

        def __del__(self):
            assert state["locked"]
            state["released"] = True

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = WhisperEngine(backend_factory=lambda *a, **kw: FailedBackend())
    with pytest.raises(RuntimeError) as caught:
        engine.transcribe(audio)
    assert str(caught.value) == "failed model"
    assert state["released"] and not engine.loaded
