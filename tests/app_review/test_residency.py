"""Independent warm-lifetime checks: real owner-thread locks, fake native models."""

import asyncio
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from filelock import FileLock, Timeout

from contextvoice.asr._common import LazyEngine
from contextvoice.types import Transcript


@pytest.fixture
def lifetime(app_under_review, monkeypatch, tmp_path):
    modules = app_under_review
    if "keep_model_loaded" not in modules.pipeline.PipelineOptions.__dataclass_fields__:
        pytest.skip("Warm-model candidate is not merged or explicitly selected")
    from contextvoice import util

    lock = FileLock(str(tmp_path / "independent-gpu.lock"))
    events, models, destruction = [], [], []
    fault = [None]
    inference_started, finish_inference = threading.Event(), threading.Event()
    release_started, finish_release = threading.Event(), threading.Event()
    finish_inference.set()
    finish_release.set()

    def record(event):
        events.append((event, threading.get_ident()))

    @contextmanager
    def guard(timeout=-1):
        with lock.acquire(timeout=0.5):
            yield

    monkeypatch.setattr(util, "gpu_lock", guard)

    class Model:
        def __del__(self):
            destruction.append(lock.is_locked)
            record("destroy")

    class Engine(LazyEngine):
        def __init__(self, device):
            super().__init__(device, lock_timeout=0.5)
            record("construct")

        def _detect_device(self):
            record("detect")
            return "cuda"

        def _load_backend(self):
            assert lock.is_locked
            record("load")
            backend = Model()
            models.append(weakref.ref(backend))
            if fault[0] == "load":
                raise RuntimeError("independent load failure")
            return backend

        @contextmanager
        def session(self):
            record("enter")
            try:
                with super().session() as engine:
                    yield engine
            finally:
                record("exit")

        def transcribe(self, audio, ctx):
            with self._call():
                backend = self._ensure_backend()
                assert backend is not None
                record("infer")
                inference_started.set()
                assert finish_inference.wait(3)
                if fault[0] == "infer":
                    raise RuntimeError("independent inference failure")
                return Transcript("offline")

        def _release(self):
            release_started.set()
            assert finish_release.wait(3)
            assert lock.is_locked
            super()._release()
            record("release")

        def close(self):
            record("close")
            super().close()

    monkeypatch.setattr(modules.pipeline, "_symbol", lambda targets: Engine)

    def build(warm=False, device="auto"):
        options = modules.pipeline.PipelineOptions(
            keep_model_loaded=warm, device=device, fusion="none"
        )
        return modules.pipeline.create_pipeline(options)

    def available():
        def probe():
            try:
                with FileLock(lock.lock_file).acquire(timeout=0):
                    return True
            except Timeout:
                return False

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(probe).result(timeout=2)

    return SimpleNamespace(
        modules=modules,
        build=build,
        available=available,
        fault=fault,
        events=events,
        models=models,
        destruction=destruction,
        inference_started=inference_started,
        finish_inference=finish_inference,
        release_started=release_started,
        finish_release=finish_release,
        names=lambda: [name for name, _ in events],
    )


@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("device", ["auto", "cuda"])
def test_lazy_optin_residency_and_owner_thread_session(lifetime, audio, warm, device):
    rig = lifetime
    p = rig.build(warm, device)
    worker = rig.modules.worker.PipelineWorker(p)
    try:
        worker.call("prepare_context")
        with pytest.raises(rig.modules.pipeline.PipelineError, match="nonempty"):
            worker.call("transcribe", [])
        assert p.asr.instance is None and rig.events == [] and rig.available()
        for _ in range(2):
            assert worker.call("transcribe", audio).text == "offline"
        assert rig.names().count("load") == (1 if warm else 2)
        assert worker.residency["session_active"] is warm
        assert rig.available() is not warm
        assert rig.names().count("enter") == int(warm)
    finally:
        worker.close()
    assert rig.available() and all(model() is None for model in rig.models)
    assert rig.destruction == [True] * (1 if warm else 2)
    assert rig.names().count("exit") == int(warm)
    assert len({owner for _, owner in rig.events}) == 1
    assert next(owner for _, owner in rig.events) != threading.get_ident()


@pytest.mark.parametrize("fault", ["load", "infer", "resolver"])
def test_warm_failure_destroys_before_unlock_and_next_job_recovers(lifetime, audio, fault):
    rig = lifetime
    p = rig.build(True)
    rig.fault[0] = fault

    if fault == "resolver":

        def resolve(**kwargs):
            backend = p.asr.instance._backend
            assert backend is not None
            raise RuntimeError("independent resolver failure")

        p.resolver = resolve

    worker = rig.modules.worker.PipelineWorker(p)
    try:
        failed = worker.submit("transcribe", audio)
        with pytest.raises(RuntimeError, match="independent"):
            failed.result(timeout=2)
        # Keep the failing Future alive: its traceback must not retain native state.
        assert failed.exception() is not None
        assert all(model() is None for model in rig.models)
        assert rig.available() and rig.destruction == [True]
        assert worker.residency["state"] == "idle"
        rig.fault[0] = None
        p.resolver = None
        assert worker.call("transcribe", audio).text == "offline"
        assert not rig.available()
    finally:
        worker.close()
    assert rig.available() and rig.names().count("enter") == rig.names().count("exit") == 2
    assert len({owner for _, owner in rig.events}) == 1


def test_warm_option_alone_does_not_retain_direct_pipeline_gpu(lifetime, audio):
    rig = lifetime
    p = rig.build(True)
    try:
        for _ in range(2):
            assert p.transcribe(audio).text == "offline"
            assert rig.available() and not p.asr.instance.loaded
        assert rig.names().count("load") == 2 and "enter" not in rig.names()
    finally:
        p.close()


def test_owned_close_exception_still_releases_warm_session(lifetime, audio):
    rig = lifetime
    p = rig.build(True)
    worker = rig.modules.worker.PipelineWorker(p)
    worker.call("transcribe", audio)

    def fail_close():
        raise RuntimeError("independent close failure")

    p.close = fail_close
    with pytest.raises(RuntimeError, match="independent close"):
        worker.close()
    assert rig.available() and all(model() is None for model in rig.models)
    assert worker.residency["state"] == "closed"
    with pytest.raises(rig.modules.pipeline.PipelineError, match="closed"):
        worker.submit("transcribe", audio)


@pytest.mark.parametrize("warm", [False, True])
def test_concurrent_shutdown_callers_wait_for_every_accepted_job(lifetime, audio, warm):
    rig = lifetime
    rig.finish_inference.clear()
    worker = rig.modules.worker.PipelineWorker(rig.build(warm))
    first = worker.submit("transcribe", audio)
    assert rig.inference_started.wait(2)
    second = worker.submit("transcribe", audio)
    published = threading.Event()
    submit = worker._executor.submit

    def observe_finish(function, *args, **kwargs):
        result = submit(function, *args, **kwargs)
        if function == worker._finish:
            published.set()
        return result

    worker._executor.submit = observe_finish
    with ThreadPoolExecutor(max_workers=2) as closers:
        close_one = closers.submit(worker.close)
        try:
            assert published.wait(2)
            with worker._lock:
                assert worker._closed
            close_two_waiting = threading.Event()
            result = worker._close_future.result

            def observe_result(*args, **kwargs):
                close_two_waiting.set()
                return result(*args, **kwargs)

            worker._close_future.result = observe_result
            close_two_future = closers.submit(worker.close)
            assert close_two_waiting.wait(2), "Second closer returned without joining cleanup"
            assert not close_one.done() and not close_two_future.done()
            with pytest.raises(rig.modules.pipeline.PipelineError, match="closed"):
                worker.submit("transcribe", audio)
        finally:
            rig.finish_inference.set()
        assert first.result(timeout=2).text == second.result(timeout=2).text == "offline"
        close_one.result(timeout=2)
        close_two_future.result(timeout=2)
    assert rig.names().count("infer") == 2
    assert rig.names().count("enter") == rig.names().count("exit") == int(warm)
    assert rig.available() and all(model() is None for model in rig.models)
    assert len({owner for _, owner in rig.events}) == 1


@pytest.mark.parametrize("warm", [False, True])
def test_http_queries_cannot_enable_or_disable_server_residency(lifetime, wav_bytes, warm):
    from fastapi.testclient import TestClient

    rig = lifetime
    p = rig.build(warm)
    with TestClient(rig.modules.server.create_app(p)) as client:
        assert client.get("/health").json()["asr_residency"]["enabled"] is warm
        assert client.post("/context/refresh").status_code == 200
        assert p.asr.instance is None and rig.events == []
        response = client.post(
            f"/transcribe?keep_model_loaded={str(not warm).lower()}&warm_model=true&allow_cloud=true",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        health = client.get("/health").json()
        assert health["engines"]["keep_model_loaded"] is warm
        assert health["asr_residency"]["session_active"] is warm
        assert health["local_only"] and health["engines"]["asr_hints"] is False
        assert rig.available() is not warm
    # Injected pipelines stay caller-owned; the worker must still exit its session.
    assert "close" not in rig.names()
    assert rig.available() and all(model() is None for model in rig.models)


@pytest.mark.parametrize("fail", [False, True])
def test_http_repeat_cancel_holds_admission_through_native_and_destructor(
    lifetime, wav_bytes, fail
):
    rig = lifetime

    async def experiment():
        from fastapi import HTTPException
        from starlette.requests import Request

        rig.finish_inference.clear()
        rig.finish_release.clear()
        if fail:
            rig.fault[0] = "infer"
        api = rig.modules.server.create_app(rig.build(True))
        health = next(r.endpoint for r in api.routes if r.path == "/health")
        transcribe = next(r.endpoint for r in api.routes if r.path == "/transcribe")
        refresh = next(r.endpoint for r in api.routes if r.path == "/context/refresh")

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
            assert await asyncio.to_thread(rig.inference_started.wait, 2)
            for _ in range(12):
                task.cancel()
                await asyncio.sleep(0)
                assert (await health())["busy"] and not task.done()
            rig.finish_inference.set()
            assert await asyncio.to_thread(rig.release_started.wait, 2)
            for _ in range(12):
                task.cancel()
                await asyncio.sleep(0)
                assert (await health())["busy"] and not task.done()
            with pytest.raises(HTTPException) as rejected:
                await refresh(repo="other")
            assert rejected.value.status_code == 409 and not rig.available()
            rig.finish_release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            assert not (await health())["busy"] and rig.available()
            assert (await health())["asr_residency"]["state"] == "idle"
            assert all(model() is None for model in rig.models)
            assert rig.destruction == [True]
        finally:
            rig.finish_inference.set()
            rig.finish_release.set()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(api.state.worker.close)
        assert len({owner for _, owner in rig.events}) == 1

    asyncio.run(experiment())


@pytest.mark.parametrize("fail", [False, True])
def test_cancel_and_shutdown_both_wait_for_owner_thread_cleanup(lifetime, audio, fail):
    rig = lifetime

    async def experiment():
        rig.finish_inference.clear()
        rig.finish_release.clear()
        if fail:
            rig.fault[0] = "infer"
        worker = rig.modules.worker.PipelineWorker(rig.build(True))
        shutdown_queued = threading.Event()
        submit = worker._executor.submit

        def observe_shutdown(function, *args, **kwargs):
            future = submit(function, *args, **kwargs)
            if function == worker._finish:
                shutdown_queued.set()
            return future

        worker._executor.submit = observe_shutdown
        task = asyncio.create_task(worker.acall("transcribe", audio))
        closer = None
        try:
            assert await asyncio.to_thread(rig.inference_started.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
            closer = asyncio.create_task(asyncio.to_thread(worker.close))
            assert await asyncio.to_thread(shutdown_queued.wait, 2)
            rig.finish_inference.set()
            assert await asyncio.to_thread(rig.release_started.wait, 2)
            for _ in range(12):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not closer.done()
            assert not rig.available()
            rig.finish_release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
            await asyncio.wait_for(closer, 2)
            assert worker.residency["state"] == "closed"
            assert rig.available() and rig.destruction == [True]
            assert all(model() is None for model in rig.models)
            assert rig.names().count("enter") == rig.names().count("exit") == 1
        finally:
            rig.finish_inference.set()
            rig.finish_release.set()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.to_thread(worker.close)
            if closer is not None:
                await closer
        assert len({owner for _, owner in rig.events}) == 1

    asyncio.run(experiment())
