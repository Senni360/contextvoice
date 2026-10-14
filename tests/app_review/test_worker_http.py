"""Use real threads/isolated FileLock with fake model inference only."""

import _thread
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient
from filelock import FileLock

from contextvoice.asr._common import LazyEngine
from contextvoice.types import ContextBundle, Transcript


@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_native_caller_nested_filelock_worker_inference_failure_and_shutdown(
    app_under_review, monkeypatch, tmp_path, audio, device
):
    from contextvoice import util

    module = app_under_review.pipeline

    lock = FileLock(str(tmp_path / "fake-gpu.lock"))
    events = []

    @contextmanager
    def guard(timeout=-1):
        # Bound lock acquisition so a regression fails instead of hanging.
        with lock.acquire(timeout=0.5):
            yield

    monkeypatch.setattr(util, "gpu_lock", guard)

    class FakeGPU(LazyEngine):
        def __init__(self, device):
            super().__init__(device, lock_timeout=0.5)
            events.append(("construct", threading.get_ident(), device))

        def _detect_device(self):
            # Exercise newly merged auto resolution without importing hardware.
            return "cuda"

        def _load_backend(self):
            assert lock.is_locked
            events.append(("load", threading.get_ident(), None))
            return object()

        def session(self):
            pytest.fail("worker must not hold an idle session")

        def transcribe(self, audio, ctx):
            with self._call():
                self._ensure_backend()
                events.append(("infer", threading.get_ident(), None))
                if len([e for e in events if e[0] == "infer"]) == 2:
                    raise RuntimeError("fake native backend failure")
                return Transcript("offline")

        def _release(self):
            assert lock.is_locked
            self._backend = None
            events.append(("release", threading.get_ident(), None))

        def close(self):
            events.append(("close", threading.get_ident(), None))
            super().close()

    monkeypatch.setattr(module, "_symbol", lambda targets: FakeGPU)
    p = module.Pipeline(
        module._LazyEngine(["fake:Engine"], device), options=module.PipelineOptions(device=device)
    )
    worker = app_under_review.worker.PipelineWorker(p)
    done = threading.Event()
    errors = []

    def native_caller():
        try:
            assert worker.call("transcribe", audio).text == "offline"
            with pytest.raises(RuntimeError, match="fake native"):
                worker.call("transcribe", audio)
            assert worker.call("transcribe", audio).text == "offline"
        except BaseException as error:  # noqa: BLE001 - report native thread failures to pytest
            errors.append(error)
        finally:
            try:
                worker.close()
            except BaseException as error:  # noqa: BLE001 - report shutdown failure to pytest
                errors.append(error)
            done.set()

    _thread.start_new_thread(native_caller, ())
    assert done.wait(5), "native caller or worker deadlocked"
    assert not errors, repr(errors)
    assert len({event[1] for event in events}) == 1
    assert events[0][2] == device
    assert [e[0] for e in events].count("load") == 3
    assert [e[0] for e in events].count("release") >= 3
    assert events[-1][0] in {"close", "release"}
    assert not lock.is_locked
    # Another thread acquires after failure/close: no leaked thread-local lock count.
    with ThreadPoolExecutor(max_workers=1) as callers:

        def acquire_elsewhere():
            with FileLock(str(tmp_path / "fake-gpu.lock")).acquire(timeout=0.5):
                return True

        assert callers.submit(acquire_elsewhere).result(timeout=2)


def test_worker_close_drains_accepted_work_rejects_new_work_and_closes_on_owner(app_under_review):
    started, release, closing = threading.Event(), threading.Event(), threading.Event()
    events = []

    class FakePipeline:
        def run(self, value):
            started.set()
            assert release.wait(3)
            events.append((value, threading.get_ident()))
            return value

        def close(self):
            events.append(("close", threading.get_ident()))

    worker = app_under_review.worker.PipelineWorker(FakePipeline())
    original = worker._executor.submit

    def observe_close(fn, *args, **kwargs):
        result = original(fn, *args, **kwargs)
        if getattr(fn, "__name__", None) in {"close", "_finish"}:
            closing.set()
        return result

    worker._executor.submit = observe_close
    first = worker.submit("run", "first")
    assert started.wait(2)
    second = worker.submit("run", "second")
    closer = threading.Thread(target=worker.close)
    closer.start()
    try:
        assert closing.wait(2)
        with pytest.raises(app_under_review.pipeline.PipelineError, match="closed"):
            worker.submit("run", "late")
    finally:
        release.set()
        closer.join(3)
    assert not closer.is_alive()
    assert (first.result(timeout=2), second.result(timeout=2)) == ("first", "second")
    assert [e[0] for e in events] == ["first", "second", "close"]
    assert len({e[1] for e in events}) == 1


def test_single_cancel_waits_for_native_completion_before_releasing_caller(app_under_review):
    async def experiment():
        started, release = threading.Event(), threading.Event()

        class FakePipeline:
            def run(self):
                started.set()
                assert release.wait(3)

        worker = app_under_review.worker.PipelineWorker(FakePipeline(), close_pipeline=False)
        task = asyncio.create_task(worker.acall("run"))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
            worker.close()

    asyncio.run(experiment())


def test_repeated_cancel_cannot_release_native_admission_early(app_under_review, wav_bytes):
    async def experiment():
        from starlette.requests import Request

        started, release = threading.Event(), threading.Event()

        class Engine:
            def transcribe(self, audio, ctx):
                started.set()
                assert release.wait(3)
                return Transcript("finished")

        app = app_under_review.server.create_app(
            app_under_review.pipeline.Pipeline(Engine(), use_gpu_lock=False)
        )
        health = next(route.endpoint for route in app.routes if route.path == "/health")
        transcribe = next(route.endpoint for route in app.routes if route.path == "/transcribe")

        async def receive():
            return {"type": "http.request", "body": wav_bytes, "more_body": False}

        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/transcribe",
                "headers": [(b"content-type", b"audio/wav")],
            },
            receive,
        )
        task = asyncio.create_task(transcribe(request))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            assert (await health())["busy"] is True
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done() and (await health())["busy"] is True
            task.cancel()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert (await health())["busy"] is True, (
                "HTTP gate released while native inference remained blocked"
            )
        finally:
            release.set()
            try:
                await task
            except asyncio.CancelledError:
                pass
            app.state.worker.close()

    asyncio.run(experiment())


def test_http_busy_rejects_other_context_refresh_and_recovers_without_cross_talk(
    app_under_review, wav_bytes
):
    started, release = threading.Event(), threading.Event()
    contexts = []
    calls = []

    class Engine:
        def transcribe(self, audio, ctx):
            calls.append(threading.get_ident())
            if len(calls) == 1:
                started.set()
                assert release.wait(4)
            return Transcript("offline")

    def collect(repo, **kwargs):
        contexts.append(repo)
        return ContextBundle(summary=repo)

    p = app_under_review.pipeline.Pipeline(Engine(), collector=collect, use_gpu_lock=False)
    with (
        TestClient(app_under_review.server.create_app(p)) as client,
        ThreadPoolExecutor(max_workers=1) as callers,
    ):
        headers = {"Content-Type": "audio/wav"}
        future = callers.submit(
            client.post, "/transcribe?repo=alpha", content=wav_bytes, headers=headers
        )
        try:
            assert started.wait(2)
            assert client.get("/health").json()["busy"] is True
            assert (
                client.post("/transcribe?repo=beta", content=wav_bytes, headers=headers).status_code
                == 409
            )
            assert client.post("/context/refresh?repo=gamma").status_code == 409
        finally:
            release.set()
        alpha = future.result(timeout=3)
        beta = client.post("/transcribe?repo=beta", content=wav_bytes, headers=headers)
        again = client.post("/transcribe?repo=alpha", content=wav_bytes, headers=headers)
        assert [r.status_code for r in (alpha, beta, again)] == [200, 200, 200]
        assert [r.json()["context"]["summary"] for r in (alpha, beta, again)] == [
            "alpha",
            "beta",
            "alpha",
        ]
        assert again.json()["stage_status"]["context"] == "hit"
        assert contexts == ["alpha", "beta"]
        assert len(set(calls)) == 1
        assert client.get("/health").json()["busy"] is False


def test_http_engine_error_is_generic_and_admission_gate_recovers(app_under_review, wav_bytes):
    calls = []

    class Engine:
        def transcribe(self, audio, ctx):
            calls.append(True)
            if len(calls) == 1:
                raise RuntimeError("synthetic private provider payload")
            return Transcript("recovered")

    p = app_under_review.pipeline.Pipeline(Engine(), use_gpu_lock=False)
    with TestClient(app_under_review.server.create_app(p)) as client:
        headers = {"Content-Type": "audio/wav"}
        bad = client.post("/transcribe", content=wav_bytes, headers=headers)
        good = client.post("/transcribe", content=wav_bytes, headers=headers)
        assert bad.status_code == 500
        assert "private" not in bad.text
        assert (good.status_code, good.json()["text"]) == (200, "recovered")
