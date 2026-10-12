"""Actual app worker cancellation/lifetime checks with bounded offline engines."""

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.app.pipeline import Pipeline, PipelineError, PipelineOptions
from contextvoice.app.worker import PipelineWorker
from contextvoice.types import ContextBundle, Transcript


def test_cancel_drains_native_call_and_closes_on_same_worker():
    started, release = threading.Event(), threading.Event()
    threads = []

    class BlockingEngine:
        def transcribe(self, audio, ctx):
            threads.append(("infer", threading.get_ident()))
            started.set()
            assert release.wait(3)
            return Transcript("offline")

        def close(self):
            threads.append(("close", threading.get_ident()))

    engine = BlockingEngine()

    class OwnedPipeline(Pipeline):
        def close(self):
            engine.close()
            super().close()

    pipeline = OwnedPipeline(engine, options=PipelineOptions(device="cpu"), use_gpu_lock=False)
    worker = PipelineWorker(pipeline)

    async def cancel_request():
        task = asyncio.create_task(worker.acall("transcribe", np.zeros(160, dtype=np.float32)))
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        await asyncio.sleep(0.02)
        assert not task.done(), "cancelled caller must wait for native inference to drain"
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    try:
        asyncio.run(cancel_request())
    finally:
        release.set()
        worker.close()
    assert threads[0][1] == threads[1][1]
    assert threads[0][1] != threading.get_ident()
    assert not pipeline.context_cache.entries
    with pytest.raises(PipelineError):
        worker.call("prepare_context")


def test_actual_pipeline_fresh_cached_provided_context_status():
    calls = []

    class Engine:
        def transcribe(self, audio, ctx):
            return Transcript("offline")

    def collector(**kwargs):
        calls.append(1)
        return ContextBundle(summary="real collector test")

    pipeline = Pipeline(
        Engine(), collector=collector, options=PipelineOptions(device="cpu"), use_gpu_lock=False
    )
    worker = PipelineWorker(pipeline)
    try:
        fresh = worker.call("transcribe", np.zeros(160, dtype=np.float32), refresh_context=True)
        cached = worker.call("transcribe", np.zeros(160, dtype=np.float32))
        provided = worker.call("transcribe", np.zeros(160, dtype=np.float32), ctx=fresh.context)
        assert fresh.stage_status["context"] == "refresh"
        assert cached.stage_status["context"] == "hit"
        assert provided.stage_status["context"] == "provided"
        assert len(calls) == 1
    finally:
        worker.close()


def test_benchmark_session_enters_infers_releases_on_model_thread(monkeypatch):
    import importlib
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    runner = importlib.import_module("performance_run")
    events = []

    class Engine:
        loaded = False

        @contextmanager
        def session(self):
            self.loaded = True
            events.append(("enter", threading.get_ident()))
            try:
                yield self
            finally:
                self.loaded = False
                events.append(("exit", threading.get_ident()))

        def transcribe(self, audio, ctx):
            assert self.loaded
            events.append(("infer", threading.get_ident()))
            return Transcript("offline")

        def close(self):
            self.loaded = False
            events.append(("close", threading.get_ident()))

    monkeypatch.setattr(runner, "TinyWhisper", lambda device: Engine())
    pipeline = runner.build_pipeline(SimpleNamespace(engine="tiny", device="cpu", fusion="none"))
    worker = PipelineWorker(pipeline)
    try:
        worker.call("begin_batch")
        worker.call("prepare_model")
        worker.call("transcribe", np.zeros(160, dtype=np.float32))
        pipeline.lifetime_events.append({"operation": "snapshot-test", "wall_ms": 1})
        snapshot = worker.call("model_state")
        worker.call("reset_lifetime_events")
        assert snapshot["lifetime_events"] == [{"operation": "snapshot-test", "wall_ms": 1}]
        released = worker.call("end_batch")
        assert released["loaded"] is False
    finally:
        worker.close()
    assert {name for name, _ in events} == {"enter", "infer", "exit", "close"}
    assert len({owner for _, owner in events}) == 1
    assert events[0][1] != threading.get_ident()
