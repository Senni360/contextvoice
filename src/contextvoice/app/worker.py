"""One model-owning thread; optional, explicit ASR residency after first use."""

from __future__ import annotations

import asyncio
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from .pipeline import Pipeline, PipelineError


class PipelineWorker:
    """Construct lazy backends, infer, refresh context and close on the same thread.

    By default ASR GPU backends release after each clip. Explicit warm mode
    enters/exits ASR session() only on this thread, exclusively reserving CUDA
    until shutdown, a failed job, or a drained request cancellation.
    Shutdown drains accepted work before releasing owned pipeline resources.
    """

    def __init__(self, pipeline: Pipeline, *, close_pipeline: bool = True):
        self.pipeline = pipeline
        self.close_pipeline = close_pipeline
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="contextvoice-model")
        self._lock = threading.Lock()
        self._closed = False
        self._model_thread: threading.Thread | None = None
        self._invoke_depth = 0
        self._close_future: Future | None = None
        self._warm = bool(getattr(getattr(pipeline, "options", None), "keep_model_loaded", False))
        self._session: Any = None
        self._residency = {
            "enabled": self._warm,
            "state": "idle" if self._warm else "disabled",
            "session_active": False,
            "device": None,
            "gpu_exclusive": False,
        }

    @property
    def residency(self) -> dict[str, Any]:
        """A nonblocking snapshot; never resolve auto or load a model for health."""
        with self._lock:
            return dict(self._residency)

    def _state(self, state: str, *, active: bool = False, device: str | None = None):
        with self._lock:
            self._residency.update(
                state=state,
                session_active=active,
                device=device,
                gpu_exclusive=active and device == "cuda",
            )

    def _ensure_session(self) -> None:
        if self._session is not None:
            return
        self._state("loading")
        try:
            session = getattr(self.pipeline.asr, "session", None)
            if not callable(session):
                raise PipelineError(
                    "Selected ASR does not support session(); remove --warm-model "
                    "or choose Whisper/Parakeet."
                )
            manager = session()
            engine = manager.__enter__()
        except BaseException:
            self._state("idle")
            raise
        self._session = manager
        try:
            device = getattr(engine, "effective_device", None)
            self._state("resident", active=True, device=device)
        except BaseException:
            self._release_session(sys.exc_info())
            raise

    def _release_session(self, exc_info=(None, None, None)) -> None:
        if self._session is None:
            return
        manager, self._session = self._session, None
        self._state("releasing", active=True, device=self.residency["device"])
        try:
            manager.__exit__(*exc_info)
        finally:
            self._state("idle")

    def _invoke(self, method: str, args: tuple, kwargs: dict) -> Any:
        self._model_thread = threading.current_thread()
        self._invoke_depth += 1
        try:
            if method == "_release_worker_model":
                return self._release_session()
            if self._warm:
                with self.pipeline._interactive_asr(self._ensure_session):
                    return getattr(self.pipeline, method)(*args, **kwargs)
            return getattr(self.pipeline, method)(*args, **kwargs)
        except BaseException:
            # Pass failure frames into ASR's existing safe lifetime cleanup.
            if self._invoke_depth == 1:
                self._release_session(sys.exc_info())
            raise
        finally:
            self._invoke_depth -= 1

    def submit(self, method: str, *args: Any, **kwargs: Any) -> Future:
        if threading.current_thread() is self._model_thread:
            # Nested calls belong to the accepted parent job, even during drain.
            # Waiting on another queued job here would deadlock the single thread.
            future = Future()
            try:
                future.set_result(self._invoke(method, args, kwargs))
            except BaseException as exc:  # noqa: BLE001 - match executor Future semantics
                future.set_exception(exc)
            return future
        with self._lock:
            if self._closed:
                raise PipelineError("Pipeline worker is closed")
            return self._executor.submit(self._invoke, method, args, kwargs)

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self.submit(method, *args, **kwargs).result()

    def warmup(self, **kwargs: Any) -> dict[str, Any]:
        """Eager service startup on the model-owning thread, with normal cleanup."""
        return self.call("warmup", **kwargs)

    async def awarmup(self, **kwargs: Any) -> dict[str, Any]:
        """Await eager startup while preserving cancellation/drain guarantees."""
        return await self.acall("warmup", **kwargs)

    def release_model(self) -> None:
        """Yield the shared GPU on its owner thread; the next request reloads it."""
        self.call("_release_worker_model")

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
            if self._warm:
                with self._lock:
                    cleanup = (
                        self._close_future
                        if self._closed
                        else self._executor.submit(self._release_session)
                    )
                drained = asyncio.wrap_future(cleanup)
                while not drained.done():
                    try:
                        await asyncio.shield(drained)
                    except asyncio.CancelledError:
                        continue
                    except BaseException:  # noqa: BLE001 - preserve the already pending cancellation
                        break
                if not drained.cancelled():
                    drained.exception()
            raise

    def _finish(self) -> None:
        try:
            try:
                self._release_session()
            except BaseException:
                try:
                    if self.close_pipeline:
                        self.pipeline.close()
                except BaseException:  # noqa: BLE001, S110 - preserve session failure without logging
                    pass  # The original session failure takes precedence.
                raise
            else:
                if self.close_pipeline:
                    self.pipeline.close()
        finally:
            self._state("closed")

    def close(self) -> None:
        if threading.current_thread() is self._model_thread:
            raise PipelineError(
                "Close the pipeline worker from its caller thread after work drains"
            )
        with self._lock:
            if not self._closed:
                self._closed = True
                self._close_future = self._executor.submit(self._finish)
            closed = self._close_future
        try:
            closed.result()
        finally:
            self._executor.shutdown(wait=True)
