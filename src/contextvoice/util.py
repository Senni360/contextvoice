"""Small shared helpers: GPU lock and timing."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator

from filelock import FileLock

from .config import LOCKS_DIR

_GPU_LOCK = FileLock(str(LOCKS_DIR / "gpu.lock"))


@contextlib.contextmanager
def gpu_lock(timeout: float = -1) -> Iterator[None]:
    """Hold for any GPU job longer than ~2 minutes or above ~4 GB VRAM.

    The machine has one 12 GB RTX 3060 shared by every worker.
    """
    with _GPU_LOCK.acquire(timeout=timeout):
        yield


@contextlib.contextmanager
def timer() -> Iterator[dict]:
    out: dict = {}
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["ms"] = (time.perf_counter() - t0) * 1000
