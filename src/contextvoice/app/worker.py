"""One model-owning thread per interactive pipeline; no idle GPU session."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from .pipeline import Pipeline, PipelineError


class PipelineWorker:
    """Construct lazy backends, infer, refresh context and close on the same thread.

    CPU backends already cache between calls. Deliberately never enter session():
    ASR GPU backends must release after each clip for the other sprint workers.
    Shutdown drains accepted work before releasing owned pipeline resources.
    """

    def __init__(self, pipeline: Pipeline, *, close_pipeline: bool = True):
        self.pipeline = pipeline
        self.close_pipeline = close_pipeline
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="contextvoice-model")
        self._lock = threading.Lock()
        self._closed = False

    def submit(self, method: str, *args: Any, **kwargs: Any) -> Future:
        with self._lock:
            if self._closed:
                raise PipelineError("Pipeline worker is closed")
            return self._executor.submit(getattr(self.pipeline, method), *args, **kwargs)

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self.submit(method, *args, **kwargs).result()

    async def acall(self, method: str, *args: Any, **kwargs: Any) -> Any:
        # Shield running native inference from request cancellation: the caller's
        # admission gate remains held until inference completes.
        future = asyncio.wrap_future(self.submit(method, *args, **kwargs))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            # Every shield can itself be cancelled. Keep admission held through
            # any number of cancellations until the native job actually ends.
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    continue
                except Exception:  # noqa: BLE001 - cancellation wins over a native job failure
                    break
            if not future.cancelled():
                future.exception()  # Retrieve a failed job's exception even after cancellation.
            raise

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            closed = self._executor.submit(self.pipeline.close) if self.close_pipeline else None
        try:
            if closed:
                closed.result()
        finally:
            self._executor.shutdown(wait=True)
