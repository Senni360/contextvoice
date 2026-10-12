"""Audio validation and shared, GPU-safe model lifetime."""

from __future__ import annotations

import gc
import time
import traceback
from contextlib import contextmanager, nullcontext
from threading import RLock

import numpy as np

from contextvoice import util
from contextvoice.types import SAMPLE_RATE, Transcript


def validated_audio(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio)
    if a.ndim != 1 or a.dtype.kind != "f":
        raise ValueError("ASR expects mono floating-point audio at 16000 Hz; use as_mono16k")
    if not np.isfinite(a).all():
        raise ValueError("ASR audio contains NaN or infinity")
    return np.ascontiguousarray(a, dtype=np.float32)


class LazyEngine:
    """CPU models cache; GPU models live only inside a call or locked session."""

    name: str

    def __init__(self, device: str, lock_timeout: float):
        if device not in {"cpu", "cuda", "auto"}:
            raise ValueError("device must be cpu, cuda, or auto")
        self.device = device
        self.lock_timeout = lock_timeout
        self._backend = None
        self._mutex = RLock()
        self._session_depth = 0

    @property
    def loaded(self) -> bool:
        return self._backend is not None

    def _gpu_guard(self):
        return util.gpu_lock(timeout=self.lock_timeout) if self.device != "cpu" else nullcontext()

    def _load_backend(self):
        raise NotImplementedError

    def _ensure_backend(self):
        if self._backend is None:
            self._backend = self._load_backend()
        return self._backend

    def _release(self):
        # Drop native CTranslate2 / ORT sessions, including their VRAM allocations.
        self._backend = None
        gc.collect()

    def close(self) -> None:
        """Release the model. Reuse after close lazily loads a fresh backend."""
        with self._mutex, self._gpu_guard():
            self._release()

    @contextmanager
    def session(self):
        """Hold the GPU lock and cache a model for several calls; close on exit.

        Sessions nest safely on the same thread. A GPU session must remain short
        enough to allow other sprint workers to use the shared GPU.
        """
        with self._mutex, self._gpu_guard():
            self._session_depth += 1
            try:
                self._ensure_backend()
                yield self
            except BaseException as error:
                self._clear_failed_backend_frames(error)
                raise
            finally:
                self._session_depth -= 1
                if not self._session_depth:
                    self._release()

    @contextmanager
    def _call(self):
        with self._mutex, self._gpu_guard():
            # latency includes cold loading, inference and conversion; not lock wait/release.
            start = time.perf_counter()
            try:
                yield start
            except BaseException as error:
                self._clear_failed_backend_frames(error)
                raise
            finally:
                if self.device != "cpu" and not self._session_depth:
                    self._release()

    @staticmethod
    def _clear_failed_backend_frames(error):
        # A caught native-backend exception can otherwise retain a model through
        # traceback frame locals after the GPU lock has been released. Preserve
        # stack locations/messages but drop locals in completed backend frames.
        seen = set()
        while error is not None and id(error) not in seen:
            seen.add(id(error))
            traceback.clear_frames(error.__traceback__)
            error = error.__cause__ or error.__context__

    def _empty(self) -> Transcript:
        return Transcript(text="", engine=self.name)


def duration(audio: np.ndarray) -> float:
    return len(audio) / SAMPLE_RATE
