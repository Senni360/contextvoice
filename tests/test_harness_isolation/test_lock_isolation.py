"""Hardware-free regressions for the offline pytest lock namespace."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from contextvoice.config_paths import default_data_root

TEST_TEMP = default_data_root() / "runs/test-temp"
HARNESS = Path(__file__).resolve().parents[1] / "conftest.py"


def deny_production_acquisitions(monkeypatch):
    from filelock import BaseFileLock

    from contextvoice import config

    acquire = BaseFileLock.acquire

    def checked(lock, *args, **kwargs):
        assert Path(lock.lock_file) not in {
            config.LOCKS_DIR / "gpu.lock", config.LOCKS_DIR / "spend.lock"
        }
        return acquire(lock, *args, **kwargs)

    monkeypatch.setattr(BaseFileLock, "acquire", checked)


def test_mocked_auto_pipeline_never_acquires_physical_lock(monkeypatch):
    import numpy as np
    from filelock import BaseFileLock

    from contextvoice import config, util
    from contextvoice.app.pipeline import Pipeline
    from contextvoice.types import Transcript

    production_path = config.LOCKS_DIR / "gpu.lock"
    acquire = BaseFileLock.acquire
    acquired = []

    def checked_acquire(lock, *args, **kwargs):
        path = Path(lock.lock_file)
        assert path != production_path, f"mocked Pipeline attempted physical lock: {path}"
        acquired.append(path)
        return acquire(lock, *args, **kwargs)

    monkeypatch.setattr(BaseFileLock, "acquire", checked_acquire)

    class FakeASR:
        def transcribe(self, audio, ctx):
            assert util._GPU_LOCK.is_locked
            return Transcript("mock only")

    pipeline = Pipeline(FakeASR(), auto_fusion=False)
    assert pipeline.options.device == "auto" and pipeline.use_gpu_lock
    assert pipeline.transcribe(np.zeros(16, dtype=np.float32)).text == "mock only"
    pipeline.close()
    # The fake backend has no native close hook; only transcription needs the lock.
    assert len(acquired) == 1
    assert all(path.is_relative_to(TEST_TEMP) for path in acquired)


def test_spend_and_pricing_use_real_isolated_storage(monkeypatch):
    from contextvoice import config, llm

    deny_production_acquisitions(monkeypatch)
    read_text, open_file = Path.read_text, Path.open
    production = {config.RUNS_DIR / "spend.jsonl", config.RUNS_DIR / "openrouter-pricing.json"}

    def checked_read(path, *args, **kwargs):
        assert path not in production
        return read_text(path, *args, **kwargs)

    def checked_open(path, *args, **kwargs):
        assert path not in production
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", checked_read)
    monkeypatch.setattr(Path, "open", checked_open)
    monkeypatch.setattr(llm.httpx, "get", lambda *a, **k: pytest.fail("unmocked HTTP"))
    assert llm.LEDGER.is_relative_to(TEST_TEMP)
    assert llm.RUNS_DIR == llm.LEDGER.parent
    assert llm.spent_usd() == 0
    with llm._LEDGER_LOCK:
        llm._append({"tag": "offline-proof", "cost_usd": 0.25})
        # The real spend guard is reentrant, including the nested total read.
        assert llm.spent_usd() == 0.25
    assert not llm._LEDGER_LOCK.is_locked
    (llm.RUNS_DIR / "openrouter-pricing.json").write_text(
        json.dumps([{"id": "fake/model", "pricing": {"request": "0.03"}}]), encoding="utf-8"
    )
    assert llm._pricing("fake/model")["request"] == 0.03


@pytest.mark.parametrize("guard", ["gpu", "spend"])
def test_real_thread_exclusion_reentrancy_and_exception_release(guard, monkeypatch):
    from filelock import FileLock, Timeout

    from contextvoice import llm, util

    deny_production_acquisitions(monkeypatch)
    lock = util._GPU_LOCK if guard == "gpu" else llm._LEDGER_LOCK
    context = util.gpu_lock if guard == "gpu" else lock.acquire

    def blocked():
        # Same FileLock from another thread must not inherit the owner's counter.
        with pytest.raises(Timeout), context(timeout=0):
            pytest.fail("other thread acquired held lock")
        # An independent FileLock proves actual OS exclusion, not just counters.
        with pytest.raises(Timeout), FileLock(lock.lock_file).acquire(timeout=0):
            pytest.fail("independent lock acquired held file")

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="synthetic"), context(timeout=0):
            with context(timeout=0):
                assert lock.lock_counter == 2
            assert lock.lock_counter == 1
            pool.submit(blocked).result(timeout=5)
            raise RuntimeError("synthetic")
        assert not lock.is_locked

        def available():
            with FileLock(lock.lock_file).acquire(timeout=0):
                pass

        pool.submit(available).result(timeout=5)


@pytest.mark.parametrize("guard", ["gpu", "spend"])
def test_real_process_exclusion_and_crash_cleanup(guard, monkeypatch):
    from filelock import FileLock

    from contextvoice import llm, util

    deny_production_acquisitions(monkeypatch)
    lock = util._GPU_LOCK if guard == "gpu" else llm._LEDGER_LOCK
    code = """
import os, sys
from filelock import FileLock, Timeout
try:
    with FileLock(sys.argv[1]).acquire(timeout=0):
        if sys.argv[2] == 'crash':
            os._exit(73)
        print('acquired')
except Timeout:
    print('blocked')
"""

    def probe(mode="normal"):
        return subprocess.run(
            [sys.executable, "-B", "-c", code, lock.lock_file, mode],
            check=False, capture_output=True, text=True, timeout=15,
        )

    with lock:
        result = probe()
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "blocked"
    result = probe()
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "acquired"
    assert probe("crash").returncode == 73
    with FileLock(lock.lock_file).acquire(timeout=0):
        pass


@pytest.mark.parametrize("warm", [False, True])
def test_default_guard_covers_fake_backend_destruction_and_worker_shutdown(warm, monkeypatch):
    import numpy as np
    from filelock import FileLock, Timeout

    from contextvoice import util
    from contextvoice.app.pipeline import Pipeline, PipelineOptions
    from contextvoice.app.worker import PipelineWorker
    from contextvoice.asr._common import LazyEngine
    from contextvoice.types import Transcript

    deny_production_acquisitions(monkeypatch)
    destruction = []

    class Backend:
        def __del__(self):
            destruction.append(util._GPU_LOCK.is_locked)

    class FakeEngine(LazyEngine):
        name = "fake-backend-no-inference"

        def __init__(self):
            super().__init__("cuda", lock_timeout=1)

        def _load_backend(self):
            assert util._GPU_LOCK.is_locked
            return Backend()

        def transcribe(self, audio, ctx):
            with self._call():
                self._ensure_backend()
                return Transcript("mock only")

    worker = PipelineWorker(Pipeline(
        FakeEngine(), options=PipelineOptions(keep_model_loaded=warm), auto_fusion=False
    ))
    try:
        for _ in range(2):
            assert worker.call("transcribe", np.zeros(16, dtype=np.float32)).text == "mock only"
        assert destruction == ([] if warm else [True, True])
        if warm:
            with pytest.raises(Timeout):
                FileLock(util._GPU_LOCK.lock_file).acquire(timeout=0)
    finally:
        worker.close()
    assert destruction == ([True] if warm else [True, True])
    with FileLock(util._GPU_LOCK.lock_file).acquire(timeout=0):
        pass


def test_cold_pytest_import_order_markers_teardown_and_process_namespaces(tmp_path):
    """Fresh pytest processes prove setup is lazy and teardown restores production.

    Synthetic marked tests inspect paths only: they never acquire production
    locks or call hardware, models, services, or paid providers.
    """
    tests = tmp_path / "test_cold.py"
    observations = tmp_path / "observations.json"
    tests.write_text('''
import json, sys
from pathlib import Path
import pytest

observed = {}

def test_00_setup_is_lazy():
    assert not ({"contextvoice.config", "contextvoice.util", "contextvoice.llm", "torch"}
                & set(sys.modules))

@pytest.fixture
def finalizer():
    from contextvoice import util, llm
    paths = (util._GPU_LOCK.lock_file, llm._LEDGER_LOCK.lock_file)
    yield
    assert paths == (util._GPU_LOCK.lock_file, llm._LEDGER_LOCK.lock_file)
    with util.gpu_lock(timeout=0), llm._LEDGER_LOCK:
        observed["finalizer"] = paths

def test_01_late_import_and_finalizer(finalizer, monkeypatch):
    from contextvoice import util, llm
    observed["paths"] = [util._GPU_LOCK.lock_file, llm._LEDGER_LOCK.lock_file]
    observed["directory"] = str(llm.RUNS_DIR)
    assert llm.spent_usd() == 0
    with util.gpu_lock(timeout=0):
        assert util._GPU_LOCK.is_locked
    custom = lambda: "worker override"
    monkeypatch.setattr(util, "gpu_lock", custom)
    assert util.gpu_lock() == "worker override"

@pytest.mark.gpu
def test_02_gpu_marker_keeps_production():
    from contextvoice import config, util, llm
    assert Path(util._GPU_LOCK.lock_file) == config.LOCKS_DIR / "gpu.lock"
    assert Path(llm._LEDGER_LOCK.lock_file) == config.LOCKS_DIR / "spend.lock"
    assert llm.LEDGER == config.RUNS_DIR / "spend.jsonl"
    assert llm.RUNS_DIR == config.RUNS_DIR
    assert observed["paths"] == list(observed["finalizer"])
    assert not Path(observed["directory"]).exists()

@pytest.mark.network
class TestNetwork:
    def test_03_marker_keeps_production(self):
        from contextvoice import config, util, llm
        assert Path(util._GPU_LOCK.lock_file) == config.LOCKS_DIR / "gpu.lock"
        assert Path(llm._LEDGER_LOCK.lock_file) == config.LOCKS_DIR / "spend.lock"

def test_04_next_offline_test_is_fresh():
    from contextvoice import util, llm
    assert util._GPU_LOCK.lock_file != observed["paths"][0]
    assert llm._LEDGER_LOCK.lock_file != observed["paths"][1]
    Path(__file__).with_name("observations.json").write_text(json.dumps(observed))
''', encoding="utf-8")
    launcher = """
import importlib.util, sys, pytest
spec = importlib.util.spec_from_file_location('isolated_harness', sys.argv[1])
plugin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plugin)
raise SystemExit(pytest.main(sys.argv[2:], plugins=[plugin]))
"""
    paths = []
    env = dict(os.environ)
    env["CONTEXTVOICE_ENV"] = str(tmp_path / "absent.env")
    for run in range(2):
        result = subprocess.run(
            [sys.executable, "-B", "-c", launcher, str(HARNESS), str(tests), "-q",
             "--confcutdir", str(tmp_path), "-c", str(HARNESS.parents[1] / "pyproject.toml"),
             "--basetemp", str(tmp_path / f"pytest-{run}")],
            check=False, env=env, capture_output=True, text=True, timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "5 passed" in result.stdout
        paths.append(json.loads(observations.read_text())["paths"])
    assert set(paths[0]).isdisjoint(paths[1])
    assert all(Path(path).is_relative_to(TEST_TEMP) for group in paths for path in group)
