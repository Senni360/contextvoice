"""Synthetic word timestamps only: no network, GPU or private recordings."""

import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest

from contextvoice.app.streaming import (
    IncrementalCorrectionAdapter,
    StreamingConfig,
    StreamingModelWorker,
    StreamingSession,
)
from contextvoice.types import SAMPLE_RATE, ContextBundle, Transcript, WordHyp


def audio(start, end):
    return (
        np.arange(round(start * SAMPLE_RATE), round(end * SAMPLE_RATE), dtype=np.float32)
        / SAMPLE_RATE
    )


def wait_for(session, key, count):
    deadline = time.perf_counter() + 3
    while time.perf_counter() < deadline:
        snap = session.snapshot()
        if snap.metrics[key] >= count:
            return snap
        time.sleep(0.002)
    pytest.fail(f"worker did not reach {key}={count}")


class Engine:
    def __init__(self):
        self.windows = []
        self.threads = []
        self.session_thread = None
        self.released = False

    @contextmanager
    def session(self):
        self.session_thread = threading.get_ident()
        try:
            yield
        finally:
            self.released = True

    def transcribe(self, samples, ctx=None):
        start = float(samples[0])
        end = start + len(samples) / SAMPLE_RATE
        self.windows.append((start, end))
        self.threads.append(threading.get_ident())
        words = [
            WordHyp(f"word{i}", i - 0.7 - start, i - start, 0.9)
            for i in range(1, 20)
            if i - 0.7 >= start and i <= end + 0.0001
        ]
        return Transcript(" ".join(w.text for w in words), words, "fixture")


def test_real_background_progress_then_only_tail_at_stop():
    engine = Engine()
    with StreamingSession(engine) as session:
        session.push(audio(0, 3))
        wait_for(session, "incremental_calls", 1)
        assert session.snapshot().stable_text == ""
        session.push(audio(3, 6))
        wait_for(session, "committed_words", 3)
        assert session.snapshot().stable_text == "word1 word2 word3"
        session.push(audio(6, 9))
        wait_for(session, "committed_words", 6)
        session.push(audio(9, 9.5))
        result = session.stop()
        assert result.status == "complete"
        assert result.text == result.raw_text == " ".join(f"word{i}" for i in range(1, 10))
        assert result.metrics["final_audio_s"] == pytest.approx(4.1)
        assert engine.windows[-1][0] == pytest.approx(5.4)
        assert result.metrics["incremental_calls"] == 3
        assert session.wait_closed()
    assert engine.released
    assert set(engine.threads) == {engine.session_thread}
    assert engine.session_thread != threading.get_ident()


def test_correction_is_chunk_only_with_stable_prefix_and_final_flag():
    calls = []

    def correct(chunk, ctx, prefix, final):
        calls.append((chunk.text, prefix, final))
        return chunk.text.upper()

    with StreamingSession(Engine(), correct=correct) as session:
        session.push(audio(0, 3))
        wait_for(session, "incremental_calls", 1)
        session.push(audio(3, 6))
        wait_for(session, "correction_calls", 1)
        session.push(audio(6, 6.5))
        result = session.stop()
    assert calls == [
        ("word1 word2 word3", "", False),
        ("word4 word5 word6", "WORD1 WORD2 WORD3", True),
    ]
    assert result.text == "WORD1 WORD2 WORD3 WORD4 WORD5 WORD6"
    assert result.raw_text == "word1 word2 word3 word4 word5 word6"


def test_unstable_words_and_recent_words_do_not_commit():
    class Unstable(Engine):
        def transcribe(self, samples, ctx=None):
            transcript = super().transcribe(samples, ctx)
            if len(self.windows) == 1:
                transcript.words[1].text = "wrong"
            return transcript

    with StreamingSession(Unstable()) as session:
        session.push(audio(0, 3))
        wait_for(session, "incremental_calls", 1)
        session.push(audio(3, 6))
        wait_for(session, "incremental_calls", 2)
        assert session.snapshot().stable_raw_text == "word1"
        assert session.stop().raw_text == "word1 word2 word3 word4 word5 word6"


def test_timestamp_free_engine_stays_provisional_until_stop():
    class NoTimes:
        def transcribe(self, samples, ctx=None):
            return Transcript("synthetic fixture")

    with StreamingSession(NoTimes()) as session:
        session.push(audio(0, 6))
        wait_for(session, "incremental_calls", 1)
        assert not session.snapshot().stable_text
        assert session.snapshot().provisional_text == "synthetic fixture"
        assert session.stop().text == "synthetic fixture"


@pytest.mark.parametrize("timeout", [False, -1, float("nan"), float("inf")])
def test_stop_validates_timeout(timeout):
    with StreamingSession(Engine()) as session, pytest.raises(ValueError):
        session.stop(timeout)


@pytest.mark.parametrize(
    "samples", [np.zeros((2, 2)), np.zeros(2, dtype=np.int16), np.array([float("nan")])]
)
def test_push_validates_audio(samples):
    with StreamingSession(Engine()) as session, pytest.raises(ValueError):
        session.push(samples)


def test_empty_stop_never_loads_model_and_repeated_stop_is_idempotent():
    engine = Engine()
    with StreamingSession(engine) as session:
        result = session.stop()
        assert result.status == "complete" and result.text == ""
        assert session.stop() == result
        with pytest.raises(RuntimeError):
            session.push(audio(0, 1))
    assert engine.session_thread is None


def test_queued_audio_coalesces_and_native_timeout_drops_late_result():
    entered, release = threading.Event(), threading.Event()

    class Blocked(Engine):
        def transcribe(self, samples, ctx=None):
            entered.set()
            assert release.wait(3)
            return super().transcribe(samples, ctx)

    session = StreamingSession(Blocked())
    try:
        session.push(audio(0, 3))
        assert entered.wait(2)
        for start in range(3, 8):
            session.push(audio(start, start + 1))
        started = time.perf_counter()
        result = session.stop(0.02)
        assert time.perf_counter() - started < 0.5
        assert result.status == "timed_out"
        assert result.metrics["coalesced_updates"] == 5
        assert not session.wait_closed(0)
    finally:
        release.set()
        assert session.wait_closed(3)
    assert session.snapshot().stable_text == ""
    assert session.snapshot().state == "timed_out"


def test_cancel_never_publishes_inflight_correction():
    entered, release = threading.Event(), threading.Event()

    def correct(*args):
        entered.set()
        assert release.wait(3)
        return "late result"

    session = StreamingSession(Engine(), correct=correct)
    try:
        session.push(audio(0, 1))
        result_holder = []
        stopper = threading.Thread(target=lambda: result_holder.append(session.stop()))
        stopper.start()
        assert entered.wait(2)
        session.cancel()
        stopper.join(2)
        assert result_holder[0].status == "cancelled"
    finally:
        release.set()
        assert session.wait_closed(3)
    assert "late result" not in session.snapshot().text


def test_errors_are_aggregate_only_and_correction_falls_back():
    def correct(*args):
        raise RuntimeError("PRIVATE INPUT NEVER LEAVES THIS EXCEPTION")

    with StreamingSession(Engine(), correct=correct) as session:
        session.push(audio(0, 1))
        result = session.stop()
        assert result.text == "word1"
        assert result.issues == ("correction_fallback:RuntimeError",)
        assert "PRIVATE" not in repr(result)

    class Broken:
        def transcribe(self, *args):
            raise ValueError("PRIVATE AUDIO")

    with StreamingSession(Broken()) as session:
        session.push(audio(0, 1))
        result = session.stop()
        assert result.status == "failed"
        assert result.issues == ("asr_error:ValueError",)


def test_context_is_copied_and_model_is_not_retained_when_disabled():
    engine, ctx = Engine(), ContextBundle(summary="strictly prior")
    with StreamingSession(engine, ctx, config=StreamingConfig(retain_model=False)) as session:
        ctx.summary = "future"
        assert session.ctx.summary == "strictly prior"
        session.push(audio(0, 1))
        assert session.stop().status == "complete"
    assert engine.session_thread is None


def test_adapter_uses_cumulative_raw_without_recorrecting_prefix():
    from types import SimpleNamespace

    calls = []

    class Resolver:
        def update(self, raw, **kwargs):
            calls.append((raw, kwargs))
            return SimpleNamespace(stable_text=raw.upper())

    adapter = IncrementalCorrectionAdapter(Resolver())
    assert adapter(Transcript("first"), None, "", False) == "FIRST"
    assert adapter(Transcript("second"), None, "FIRST", True) == "SECOND"
    assert calls == [
        ("first", {"stable_until": 5, "final": False}),
        ("first second", {"stable_until": 12, "final": True}),
    ]


def test_timestamp_drift_at_overlap_does_not_duplicate_committed_word():
    class Drift(Engine):
        def transcribe(self, samples, ctx=None):
            start = float(samples[0])
            end = start + len(samples) / SAMPLE_RATE
            self.windows.append((start, end))
            words = [
                WordHyp(f"word{i}", max(0, i - 0.7 - start), i - start + 0.1, 0.9)
                for i in range(1, 10)
                if i >= start and i <= end
            ]
            return Transcript(" ".join(w.text for w in words), words)

    with StreamingSession(Drift()) as session:
        session.push(audio(0, 3))
        wait_for(session, "incremental_calls", 1)
        session.push(audio(3, 6))
        wait_for(session, "committed_words", 3)
        assert session.stop().text == "word1 word2 word3 word4 word5 word6"


def test_idle_timeout_releases_model_and_audio_limit_is_atomic():
    engine = Engine()
    session = StreamingSession(engine, config=StreamingConfig(idle_timeout_s=0.05, max_audio_s=3))
    session.push(audio(0, 3))
    with pytest.raises(ValueError):
        session.push(audio(3, 4))
    assert session.wait_closed(2)
    assert session.snapshot().state == "idle_timeout"
    assert session.snapshot().received_s == 3
    assert engine.released


@pytest.mark.parametrize(
    "kw",
    [
        {"chunk_s": 0},
        {"overlap_s": float("nan")},
        {"holdback_s": -1},
        {"retain_model": 1},
        {"chunk_s": 5, "max_audio_s": 3},
    ],
)
def test_config_validation(kw):
    with pytest.raises(ValueError):
        StreamingConfig(**kw)


def test_warm_worker_reuses_one_owner_session_across_recordings():
    engine = Engine()
    with StreamingModelWorker(engine) as owner:
        assert owner.warmup()["resident"]
        for _ in range(2):
            with StreamingSession(owner) as session:
                session.push(audio(0, 1))
                assert session.stop().text == "word1"
                assert session.wait_closed()
        assert not engine.released
        assert set(engine.threads) == {engine.session_thread}
    assert engine.released
    assert owner.close()
    with pytest.raises(RuntimeError, match="closed"):
        owner.transcribe(audio(0, 1))
