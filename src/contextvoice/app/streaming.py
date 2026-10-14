"""Incremental, timestamped local ASR. No network, logging or transcript persistence.

One owner thread runs ASR and correction. Incoming audio updates coalesce into one
latest window; immutable committed words are removed from future decoding windows.
Cancellation invalidates results, but cannot interrupt an in-flight native call.
"""

from __future__ import annotations

import contextlib
import copy
import math
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Protocol

import numpy as np

from contextvoice.types import SAMPLE_RATE, ContextBundle, Transcript, WordHyp


class StreamingEngine(Protocol):
    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript: ...


Correction = Callable[[Transcript, ContextBundle | None, str, bool], str]


@dataclass(frozen=True)
class StreamingConfig:
    chunk_s: float = 3.0
    holdback_s: float = 1.0
    overlap_s: float = 0.6
    max_audio_s: float = 120.0
    idle_timeout_s: float = 15.0
    retain_model: bool = True

    def __post_init__(self):
        for name in ("chunk_s", "holdback_s", "overlap_s", "max_audio_s", "idle_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.chunk_s > self.max_audio_s:
            raise ValueError("chunk_s exceeds max_audio_s")
        if not isinstance(self.retain_model, bool):
            raise ValueError("retain_model must be boolean")  # noqa: TRY004 - config validation API


@dataclass(frozen=True)
class StreamSnapshot:
    stable_text: str = field(repr=False)
    stable_raw_text: str = field(repr=False)
    provisional_text: str = field(repr=False)
    received_s: float
    committed_s: float
    state: str
    metrics: dict = field(default_factory=dict)
    issues: tuple[str, ...] = ()

    @property
    def text(self) -> str:
        return _join(self.stable_text, self.provisional_text)


@dataclass(frozen=True)
class StreamResult:
    text: str = field(repr=False)
    raw_text: str = field(repr=False)
    status: str
    stop_latency_ms: float
    metrics: dict
    issues: tuple[str, ...] = ()


def _join(*parts: str) -> str:
    return " ".join(p.strip() for p in parts if p.strip())


def _key(text: str) -> str:
    return re.sub(r"[^\w']", "", text.casefold())


class StreamingModelWorker:
    """Explicit warm ASR owner for a bounded recording/replay cohort.

    All model/session operations stay on one owner thread. Pass this proxy to
    consecutive StreamingSessions ONLY after prior wait_closed() succeeds. Its
    engine's session holds gpu_lock; close this worker to yield the GPU. This is
    intended for a service's existing warm model or a short benchmark, not an
    unattended retained sprint session. Warmup time is separate from Stop latency.
    """

    def __init__(self, engine):
        if not callable(getattr(engine, "session", None)):
            raise TypeError("warm model worker requires an engine.session()")
        self.engine = engine
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stream-model")
        self._admission = threading.Lock()
        self._manager = None
        self._closed = False
        self._close_future = None

    def _ensure(self):
        if self._manager is None:
            manager = self.engine.session()
            manager.__enter__()
            self._manager = manager

    def _transcribe(self, audio, ctx):
        self._ensure()
        return self.engine.transcribe(audio, ctx)

    def warmup(self, timeout_s=90.0):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("warmup timeout must be finite and positive")
        started = time.perf_counter()
        with self._admission:
            if self._closed:
                raise RuntimeError("warm worker is closed")
            future = self._executor.submit(self._ensure)
        future.result(timeout_s)
        return {"startup_ms": (time.perf_counter() - started) * 1000, "resident": True}

    def transcribe(self, audio, ctx=None):
        with self._admission:
            if self._closed:
                raise RuntimeError("warm worker is closed")
            future = self._executor.submit(self._transcribe, audio, ctx)
        return future.result()

    def _release(self):
        if self._manager is not None:
            manager, self._manager = self._manager, None
            manager.__exit__(None, None, None)

    def close(self, timeout_s=90.0) -> bool:
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("close timeout must be finite and nonnegative")
        with self._admission:
            if not self._closed:
                self._closed = True
                self._close_future = self._executor.submit(self._release)
            future = self._close_future
        try:
            future.result(timeout_s)
        except TimeoutError:
            self._executor.shutdown(wait=False)
            return False
        finally:
            if future.done():
                self._executor.shutdown(wait=True)
        return True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class IncrementalCorrectionAdapter:
    """Adapt V-fast's cumulative IncrementalResolver to the chunk callback.

    Construct one adapter/resolver per recording; no import or cloud call here.
    ``last_result`` retains the resolver's proposal/status for product review.
    A broken cumulative seam disables correction for the remainder of the stream.
    """

    def __init__(self, resolver):
        self.resolver = resolver
        self.last_result = None
        self._raw = self._corrected = ""
        self._disabled = False

    def __call__(self, chunk, ctx, stable_prefix, final):
        raw = _join(self._raw, chunk.text)
        self._raw = raw
        if self._disabled:
            return chunk.text
        try:
            result = self.resolver.update(raw, stable_until=len(raw), final=final)
            self.last_result = result
            if not result.stable_text.startswith(self._corrected):
                raise ValueError("correction revised a committed prefix")
            tail = result.stable_text[len(self._corrected) :].strip()
            if not tail:
                raise ValueError("empty correction tail")
            self._corrected = result.stable_text
            return tail
        except Exception:
            self._disabled = True
            raise


class StreamingSession:
    """Push mono float32 16k chunks, poll snapshots, then Stop for the tail.

    ``correct(transcript, ctx, stable_prefix, final)`` returns ONLY the corrected
    chunk. It must apply its own cloud opt-in, spend guard and proposal gate.
    Context is copied at construction: callers supply strictly prior context.
    Timestamp-free engines work at Stop but cannot commit incremental prefixes.

    An engine is exclusively owned until ``wait_closed`` succeeds. Retention uses
    its ``session()`` on the owner thread; WhisperEngine acquires gpu_lock there.
    Never acquire gpu_lock on the caller thread around this session.
    """

    def __init__(
        self,
        engine: StreamingEngine,
        ctx: ContextBundle | None = None,
        correct: Correction | None = None,
        config: StreamingConfig | None = None,
    ):
        self.engine = engine
        self.ctx = copy.deepcopy(ctx)
        self.correct = correct
        self.config = config or StreamingConfig()
        self._cv = threading.Condition()
        self._audio = np.empty(0, dtype=np.float32)
        self._buffer_start = self._received = self._decoded = 0
        self._committed = 0.0
        self._previous: list[WordHyp] = []
        self._stable = self._raw = self._draft = ""
        self._state = "recording"
        self._stopping = self._invalidated = False
        self._issues: list[str] = []
        self._last_push = time.perf_counter()
        self._stop_started: float | None = None
        self._stop_latency_ms = 0.0
        self._metrics = {
            "asr_calls": 0,
            "incremental_calls": 0,
            "final_calls": 0,
            "correction_calls": 0,
            "asr_ms": 0.0,
            "correction_ms": 0.0,
            "final_audio_s": 0.0,
            "max_window_s": 0.0,
            "committed_words": 0,
            "coalesced_updates": 0,
            "model_ready": False,
        }
        self._busy = False
        self._thread = threading.Thread(target=self._run, name="contextvoice-stream", daemon=True)
        self._thread.start()

    def push(self, audio: np.ndarray) -> StreamSnapshot:
        a = np.asarray(audio)
        if a.ndim != 1 or a.dtype.kind != "f" or not np.isfinite(a).all():
            raise ValueError("stream expects finite mono float audio at 16000 Hz")
        with self._cv:
            if self._state != "recording" or self._stopping:
                raise RuntimeError("stream is not recording")
            if self._received + a.size > self.config.max_audio_s * SAMPLE_RATE:
                raise ValueError("stream audio limit exceeded; Stop or cancel this session")
            if a.size:
                self._audio = np.concatenate((self._audio, a.astype(np.float32)))
                self._received += a.size
                self._last_push = time.perf_counter()
                if self._busy:
                    self._metrics["coalesced_updates"] += 1
                self._cv.notify_all()
            return self._snapshot()

    def snapshot(self) -> StreamSnapshot:
        with self._cv:
            return self._snapshot()

    def _snapshot(self) -> StreamSnapshot:
        return StreamSnapshot(
            self._stable,
            self._raw,
            self._draft,
            self._received / SAMPLE_RATE,
            self._committed,
            self._state,
            dict(self._metrics),
            tuple(self._issues),
        )

    def stop(self, timeout_s: float = 15.0) -> StreamResult:
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        deadline = time.perf_counter() + timeout_s
        with self._cv:
            if self._stop_started is None:
                self._stop_started = time.perf_counter()
            self._stopping = True
            self._cv.notify_all()
            while self._state == "recording":
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    self._invalidate("timed_out")
                    break
                self._cv.wait(remaining)
            snap = self._snapshot()
            return StreamResult(
                snap.text,
                _join(snap.stable_raw_text, snap.provisional_text),
                snap.state,
                self._stop_latency_ms,
                snap.metrics,
                snap.issues,
            )

    def cancel(self) -> None:
        with self._cv:
            if self._state == "recording":
                self._invalidate("cancelled")

    def _invalidate(self, state: str) -> None:
        self._invalidated = True
        self._state = state
        if self._stop_started is not None:
            self._stop_latency_ms = (time.perf_counter() - self._stop_started) * 1000
        self._cv.notify_all()

    def wait_closed(self, timeout_s: float = 15.0) -> bool:
        self._thread.join(timeout_s)
        return not self._thread.is_alive()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.cancel()
        self.wait_closed()

    def _run(self):
        try:
            # Do not take a GPU lease until the first actual audio arrives.
            with self._cv:
                while not self._received and not self._stopping and not self._invalidated:
                    if not self._wait_input():
                        return
                if self._invalidated:
                    return
                if not self._received:
                    self._finish()
                    return
            session = getattr(self.engine, "session", None)
            guard = (
                session()
                if self.config.retain_model and callable(session)
                else contextlib.nullcontext()
            )
            with guard:
                with self._cv:
                    self._metrics["model_ready"] = True
                self._decode_loop()
        except Exception as error:  # noqa: BLE001 - native errors must never log private inputs
            # Provider/native exception messages can contain private inputs.
            with self._cv:
                if not self._invalidated:
                    self._issues.append("asr_error:" + type(error).__name__)
                    self._invalidate("failed")
        finally:
            with self._cv:
                self._audio = np.empty(0, dtype=np.float32)
                self._previous = []
                self._cv.notify_all()

    def _wait_input(self) -> bool:
        remaining = self.config.idle_timeout_s - (time.perf_counter() - self._last_push)
        if remaining <= 0:
            self._invalidate("idle_timeout")
            return False
        self._cv.wait(remaining)
        return True

    def _decode_loop(self):
        hop = round(self.config.chunk_s * SAMPLE_RATE)
        while True:
            with self._cv:
                while (
                    not self._invalidated
                    and not self._stopping
                    and self._received - self._decoded < hop
                ):
                    if not self._wait_input():
                        return
                if self._invalidated:
                    return
                final = self._stopping
                end = self._received
                start = max(
                    self._buffer_start,
                    round(max(0, self._committed - self.config.overlap_s) * SAMPLE_RATE),
                )
                audio = self._audio[start - self._buffer_start : end - self._buffer_start].copy()
                self._busy = True
            t0 = time.perf_counter()
            transcript = self.engine.transcribe(audio, self.ctx) if audio.size else Transcript("")
            elapsed = (time.perf_counter() - t0) * 1000
            with self._cv:
                if self._invalidated:
                    return
                self._decoded = end
                self._metrics["asr_calls"] += 1
                self._metrics["final_calls" if final else "incremental_calls"] += 1
                self._metrics["asr_ms"] += elapsed
                self._metrics["max_window_s"] = max(
                    self._metrics["max_window_s"], audio.size / SAMPLE_RATE
                )
                if final:
                    self._metrics["final_audio_s"] = audio.size / SAMPLE_RATE
            self._apply(transcript, start / SAMPLE_RATE, end / SAMPLE_RATE, final)
            with self._cv:
                self._busy = False
                if self._invalidated:
                    return
                if final:
                    self._finish()
                    return

    def _words(self, transcript, offset, end):
        words = []
        for word in transcript.words:
            start, finish = word.start + offset, word.end + offset
            if (
                not math.isfinite(start)
                or not math.isfinite(finish)
                or start < offset - 0.05
                or finish < start
                or finish > end + 0.25
            ):
                raise ValueError("invalid ASR word timestamps")
            # Boundary overlap is acoustic context, never a second output copy.
            if (
                finish > self._committed + 0.04
                and (start + finish) / 2 > self._committed
                and word.text.strip()
            ):
                words.append(WordHyp(word.text.strip(), start, finish, word.prob))
        if any(b.start < a.start for a, b in pairwise(words)):
            raise ValueError("unordered ASR word timestamps")
        return words

    def _apply(self, transcript, offset, end, final):
        with self._cv:
            words = self._words(transcript, offset, end)
            if final:
                selected = words
            else:
                selected = []
                for previous, current in zip(self._previous, words):
                    if (
                        not _key(current.text)
                        or _key(previous.text) != _key(current.text)
                        or abs(previous.end - current.end) > 0.5
                        or current.end > end - self.config.holdback_s
                    ):
                        break
                    selected.append(current)
            # Missing timestamps: retain the full hypothesis until Stop. After
            # a prefix commit this cannot safely distinguish overlapping words.
            if not transcript.words and transcript.text.strip() and self._committed > 0:
                raise ValueError("ASR lost timestamps after a prefix commit")
            chunk_text = _join(*(w.text for w in selected))
            if final and not transcript.words:
                chunk_text = transcript.text.strip()
            prefix = self._stable
            draft = (
                _join(*(w.text for w in words[len(selected) :]))
                if words
                else transcript.text.strip()
            )
            self._draft = _join(chunk_text, draft) if not final else chunk_text
        corrected = chunk_text
        issue = None
        correction_ms = 0.0
        if chunk_text and self.correct is not None:
            started = time.perf_counter()
            try:
                chunk = Transcript(chunk_text, selected, engine=transcript.engine)
                corrected = self.correct(chunk, self.ctx, prefix, final)
                if not isinstance(corrected, str) or not corrected.strip():
                    raise ValueError("empty correction")
            except Exception as error:  # noqa: BLE001 - private provider errors become codes only
                corrected = chunk_text
                issue = "correction_fallback:" + type(error).__name__
            correction_ms = (time.perf_counter() - started) * 1000
        with self._cv:
            if self._invalidated:
                return
            if issue and issue not in self._issues:
                self._issues.append(issue)
            if chunk_text and self.correct is not None:
                self._metrics["correction_calls"] += 1
                self._metrics["correction_ms"] += correction_ms
            self._stable = _join(self._stable, corrected)
            self._raw = _join(self._raw, chunk_text)
            self._draft = "" if final else draft
            if selected:
                self._committed = selected[-1].end
                self._metrics["committed_words"] += len(selected)
            self._previous = words[len(selected) :]
            # Keep only overlap + uncommitted audio, including pushes during ASR.
            retain_from = round(max(0, self._committed - self.config.overlap_s) * SAMPLE_RATE)
            discard = max(0, retain_from - self._buffer_start)
            self._audio = self._audio[discard:].copy()
            self._buffer_start += discard

    def _finish(self):
        self._state = "complete"
        if self._stop_started is not None:
            self._stop_latency_ms = (time.perf_counter() - self._stop_started) * 1000
        self._cv.notify_all()
