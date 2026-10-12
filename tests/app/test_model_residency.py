"""Real ASR lifetime contract with fake native models and a temporary GPU lock."""

import asyncio
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from filelock import FileLock, Timeout

from contextvoice import util
from contextvoice.app.desktop import run_desktop
from contextvoice.app.pipeline import Pipeline, PipelineError, PipelineOptions, create_pipeline
from contextvoice.app.server import create_app
from contextvoice.app.worker import PipelineWorker
from contextvoice.asr._common import LazyEngine
from contextvoice.cli import app, build_parser
from contextvoice.types import Transcript


@pytest.fixture
def rig(monkeypatch, tmp_path):
    lock = FileLock(str(tmp_path / "mock-gpu.lock"))
    events, models, destruction = [], [], []

    def record(name):
        events.append((name, threading.get_ident()))

    @contextmanager
    def guard(timeout=-1):
        with lock.acquire(timeout=timeout):
            record("lock")
            yield

    monkeypatch.setattr(util, "gpu_lock", guard)

    class Backend:
        def __del__(self):
            # is_locked is thread-local, just like the production GPU FileLock.
            destruction.append(lock.is_locked)
            record("destroy")

    class Engine(LazyEngine):
        name = "mock-native"

        def __init__(self, device="cuda"):
            super().__init__(device, 1)
            self.fail_load = False
            self.fail_infer = False
            self.started = self.finish = None
            record("construct")

        def _load_backend(self):
            record("load")
            backend = Backend()
            models.append(weakref.ref(backend))
            if self.fail_load:
                raise RuntimeError("load failed with backend in traceback")
            return backend

        @contextmanager
        def session(self):
            with super().session() as engine:
                record("enter")
                try:
                    yield engine
                finally:
                    record("exit")

        def transcribe(self, audio, ctx=None):
            with self._call():
                self._ensure_backend()
                record("infer")
                if self.started:
                    self.started.set()
                    assert self.finish.wait(5)
                if self.fail_infer:
                    raise RuntimeError("inference failed")
                return Transcript("offline")

        def close(self):
            record("close")
            super().close()

    engine = Engine()

    def pipeline(warm=True, **kwargs):
        return Pipeline(
            engine,
            options=PipelineOptions(keep_model_loaded=warm, device="cuda", fusion="none"),
            auto_context=False,
            **kwargs,
        )

    return SimpleNamespace(
        engine=engine,
        Engine=Engine,
        pipeline=pipeline,
        events=events,
        models=models,
        destruction=destruction,
        lock=lock,
        names=lambda: [name for name, _ in events],
    )


def gpu_available(rig):
    def probe():
        try:
            with FileLock(rig.lock.lock_file).acquire(timeout=0):
                return True
        except Timeout:
            return False

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(probe).result(timeout=3)


@pytest.mark.parametrize("warm", [False, True])
def test_explicit_lifetime_lock_and_destructor_ownership(rig, audio, warm):
    worker = PipelineWorker(rig.pipeline(warm))
    try:
        worker.call("prepare_context")
        assert rig.names() == ["construct"]
        assert gpu_available(rig)
        for _ in range(2):
            assert worker.call("transcribe", audio).text == "offline"
        assert rig.names().count("load") == (1 if warm else 2)
        assert worker.residency["session_active"] is warm
        assert worker.residency["gpu_exclusive"] is warm
        assert gpu_available(rig) is not warm
    finally:
        worker.close()
    worker.close()
    assert worker.residency["state"] == "closed"
    assert all(model() is None for model in rig.models)
    assert rig.destruction == [True] * (1 if warm else 2)
    assert gpu_available(rig)
    assert len({thread for name, thread in rig.events if name != "construct"}) == 1
    assert rig.names().count("enter") == rig.names().count("exit") == int(warm)


def test_invalid_audio_and_unused_shutdown_never_enter_session(rig):
    worker = PipelineWorker(rig.pipeline())
    with pytest.raises(PipelineError, match="nonempty"):
        worker.call("transcribe", [])
    worker.call("prepare_context")
    assert rig.names() == ["construct"]
    worker.close()
    assert "load" not in rig.names() and "enter" not in rig.names()
    assert gpu_available(rig)


@pytest.mark.parametrize("failure", ["load", "infer", "fusion", "interrupt"])
def test_failure_releases_model_traceback_lock_and_allows_retry(rig, audio, failure):
    p = rig.pipeline()
    if failure == "load":
        rig.engine.fail_load = True
    elif failure == "infer":
        rig.engine.fail_infer = True
    else:

        def fail(transcript, phones, ctx):
            backend = rig.engine._backend  # Deliberate native reference in a failed frame.
            assert backend is not None
            if failure == "interrupt":
                raise KeyboardInterrupt()
            raise RuntimeError("fusion failed")

        p.fusion = fail
    worker = PipelineWorker(p)
    try:
        with pytest.raises(KeyboardInterrupt if failure == "interrupt" else RuntimeError):
            worker.call("transcribe", audio)
        assert all(model() is None for model in rig.models)
        assert rig.destruction == [True]
        assert worker.residency["state"] == "idle"
        assert gpu_available(rig)
        rig.engine.fail_load = rig.engine.fail_infer = False
        p.fusion = None
        assert worker.call("transcribe", audio).text == "offline"
        assert worker.residency["session_active"]
    finally:
        worker.close()


def test_nested_worker_and_asr_sessions_are_reentrant(rig, audio):
    p = rig.pipeline()
    worker = PipelineWorker(p)
    nested = []

    def fusion(transcript, phones, ctx):
        if not nested:
            nested.append(True)
            with rig.engine.session():
                assert worker.call("transcribe", audio).text == "offline"
        from contextvoice.app.pipeline import plain_rich

        return plain_rich(transcript)

    p.fusion = fusion
    try:
        assert worker.submit("transcribe", audio).result(timeout=3).text == "offline"
        assert rig.engine.loaded and rig.names().count("load") == 1
        assert p._before_asr is None
    finally:
        worker.close()
    assert rig.destruction == [True]


def test_shutdown_drains_accepted_jobs_and_concurrent_closers(rig, audio, monkeypatch):
    rig.engine.started, rig.engine.finish = threading.Event(), threading.Event()
    worker = PipelineWorker(rig.pipeline())
    first = worker.submit("transcribe", audio)
    assert rig.engine.started.wait(3)
    second = worker.submit("transcribe", audio)
    shutdown_queued = threading.Event()
    submit = worker._executor.submit

    def observe_shutdown(function, *args, **kwargs):
        future = submit(function, *args, **kwargs)
        if function == worker._finish:
            shutdown_queued.set()
        return future

    monkeypatch.setattr(worker._executor, "submit", observe_shutdown)
    with ThreadPoolExecutor(max_workers=2) as closers:
        closed = [closers.submit(worker.close) for _ in range(2)]
        try:
            assert shutdown_queued.wait(3)
            # Waiting on the shared admission lock observes shutdown publication.
            with worker._lock:
                assert worker._closed
            with pytest.raises(PipelineError, match="closed"):
                worker.submit("transcribe", audio)
            assert not any(f.done() for f in closed)
            assert not gpu_available(rig)
        finally:
            rig.engine.finish.set()
        assert first.result(timeout=3).text == second.result(timeout=3).text == "offline"
        for future in closed:
            future.result(timeout=3)
    assert rig.names().count("infer") == 2
    assert rig.names().index("exit") > max(
        i for i, name in enumerate(rig.names()) if name == "infer"
    )
    assert gpu_available(rig) and rig.destruction == [True]


@pytest.mark.parametrize("fail", [False, True])
def test_repeated_cancellation_drains_and_releases_before_return(rig, audio, fail):
    async def experiment():
        rig.engine.started, rig.engine.finish = threading.Event(), threading.Event()
        rig.engine.fail_infer = fail
        worker = PipelineWorker(rig.pipeline(), close_pipeline=False)
        errors = []
        asyncio.get_running_loop().set_exception_handler(lambda loop, ctx: errors.append(ctx))
        task = asyncio.create_task(worker.acall("transcribe", audio))
        try:
            assert await asyncio.to_thread(rig.engine.started.wait, 3)
            for _ in range(20):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            assert not gpu_available(rig)
            rig.engine.finish.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert worker.residency["state"] == "idle"
            assert gpu_available(rig) and rig.destruction == [True]
            rig.engine.fail_infer = False
            assert (await worker.acall("transcribe", audio)).text == "offline"
        finally:
            rig.engine.finish.set()
            worker.close()
        assert rig.names().count("enter") == rig.names().count("exit") == 2
        assert errors == []

    asyncio.run(experiment())


def test_cancellation_during_release_and_shutdown_waits_for_destructors(rig, audio, monkeypatch):
    async def experiment():
        rig.engine.started, rig.engine.finish = threading.Event(), threading.Event()
        releasing, finish_release = threading.Event(), threading.Event()
        original = rig.engine._release

        def release():
            releasing.set()
            assert finish_release.wait(5)
            original()

        monkeypatch.setattr(rig.engine, "_release", release)
        worker = PipelineWorker(rig.pipeline())
        task = asyncio.create_task(worker.acall("transcribe", audio))
        closer = None
        try:
            assert await asyncio.to_thread(rig.engine.started.wait, 3)
            task.cancel()
            await asyncio.sleep(0)
            closer = asyncio.create_task(asyncio.to_thread(worker.close))
            rig.engine.finish.set()
            assert await asyncio.to_thread(releasing.wait, 3)
            for _ in range(20):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not closer.done()
            assert not gpu_available(rig)
            finish_release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            await closer
            assert gpu_available(rig) and rig.destruction == [True]
        finally:
            rig.engine.finish.set()
            finish_release.set()
            await asyncio.to_thread(worker.close)
            if closer is not None:
                await closer

    asyncio.run(experiment())


def test_cpu_residency_does_not_claim_gpu(rig, audio):
    engine = rig.Engine(device="cpu")
    p = Pipeline(
        engine,
        options=PipelineOptions(keep_model_loaded=True, device="cpu"),
        use_gpu_lock=False,
        auto_context=False,
    )
    worker = PipelineWorker(p)
    try:
        worker.call("transcribe", audio)
        assert worker.residency["device"] == "cpu"
        assert worker.residency["session_active"] and not worker.residency["gpu_exclusive"]
        assert "lock" not in rig.names() and gpu_available(rig)
    finally:
        worker.close()
    assert not engine.loaded


def test_caught_nested_failure_keeps_outer_session_alive(rig, audio):
    p = rig.pipeline()
    worker = PipelineWorker(p)
    entered = []

    def fusion(transcript, phones, ctx):
        if not entered:
            entered.append(True)
            with pytest.raises(PipelineError):
                worker.call("transcribe", [])
            assert rig.engine.loaded and worker.residency["session_active"]
        from contextvoice.app.pipeline import plain_rich

        return plain_rich(transcript)

    p.fusion = fusion
    try:
        assert worker.submit("transcribe", audio).result(timeout=3).text == "offline"
        assert rig.names().count("load") == 1
    finally:
        worker.close()
    assert rig.destruction == [True]


def test_close_failure_still_exits_session_and_stops_worker(rig, audio):
    p = rig.pipeline()

    def fail_close():
        raise RuntimeError("close failed")

    p.close = fail_close
    worker = PipelineWorker(p)
    worker.call("transcribe", audio)
    with pytest.raises(RuntimeError, match="close failed"):
        worker.close()
    assert worker.residency["state"] == "closed"
    assert rig.destruction == [True] and gpu_available(rig)
    with pytest.raises(PipelineError, match="closed"):
        worker.submit("transcribe", audio)


def test_health_is_lazy_server_owned_and_shutdown_releases_injected_session(rig, wav_bytes):
    api = create_app(rig.pipeline())
    with TestClient(api) as client:
        health = client.get("/health").json()
        assert health["engines"]["keep_model_loaded"]
        assert health["asr_residency"]["state"] == "idle"
        assert "load" not in rig.names()
        assert client.post("/context/refresh").status_code == 200
        assert "load" not in rig.names()
        response = client.post(
            "/transcribe?keep_model_loaded=false",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200
        health = client.get("/health").json()
        assert health["asr_residency"] == {
            "enabled": True,
            "state": "resident",
            "session_active": True,
            "device": "cuda",
            "gpu_exclusive": True,
        }
    assert "close" not in rig.names()  # Injected pipeline stays caller-owned.
    assert "exit" in rig.names() and gpu_available(rig)
    assert all(model() is None for model in rig.models)


def test_lazy_adapter_constructs_enters_and_closes_on_one_model_thread(rig, monkeypatch, audio):
    import contextvoice.asr

    monkeypatch.setattr(contextvoice.asr, "WhisperEngine", rig.Engine)
    p = create_pipeline(PipelineOptions(keep_model_loaded=True, device="cuda", fusion="none"))
    worker = PipelineWorker(p)
    rig.events.clear()
    try:
        worker.call("prepare_context")
        assert p.asr.instance is None and rig.events == []
        worker.call("transcribe", audio)
    finally:
        worker.close()
    assert len({thread for _, thread in rig.events}) == 1
    assert rig.names().index("exit") < rig.names().index("close")
    assert rig.destruction == [True]


def test_unsupported_engine_fails_actionably_without_inference(asr, audio):
    p = Pipeline(asr, options=PipelineOptions(keep_model_loaded=True), use_gpu_lock=False)
    worker = PipelineWorker(p)
    try:
        with pytest.raises(PipelineError, match="remove --warm-model"):
            worker.call("transcribe", audio)
        assert not asr.calls and worker.residency["state"] == "idle"
    finally:
        worker.close()


@pytest.mark.parametrize("command", ["serve", "desktop"])
def test_cli_warm_opt_in_defaults(command):
    parser = build_parser()
    assert parser.parse_args([command]).keep_model_loaded is False
    assert parser.parse_args([command, "--warm-model"]).keep_model_loaded is True
    assert PipelineOptions().keep_model_loaded is False
    with pytest.raises(PipelineError, match="boolean"):
        PipelineOptions(keep_model_loaded="false").validate()


def test_cli_and_desktop_remote_warm_rejected_before_os_access(capsys):
    assert app(["desktop", "--server-url", "http://localhost:8765", "--warm-model"]) == 2
    assert "enable --warm-model on contextvoice serve" in capsys.readouterr().err
    with pytest.raises(PipelineError, match="contextvoice serve"):
        run_desktop(
            options=PipelineOptions(keep_model_loaded=True),
            server_url="http://localhost:8765",
        )


def test_cli_warm_forwarded_and_exclusive_warning_without_os_access(monkeypatch, capsys):
    import contextvoice.app.desktop

    seen = []
    monkeypatch.setattr(contextvoice.app.desktop, "run_desktop", lambda **kw: seen.append(kw))
    assert app(["desktop", "--warm-model"]) == 0
    assert seen[0]["options"].keep_model_loaded
    assert seen[0]["paste"] is False
    assert "shared GPU lock until exit" in capsys.readouterr().err
