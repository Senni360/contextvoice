"""Offline review checks. Known defects are strict xfails until the lead fixes them."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
from filelock import FileLock

from contextvoice import config, llm, util
from contextvoice.types import as_mono16k

MESSAGES = [{"role": "user", "content": "hello"}]
WORKER = Path(__file__).with_name("process_worker.py")


@pytest.fixture(autouse=True)
def no_http(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unmocked HTTP: review has a $0 spend cap")
    monkeypatch.setattr(httpx, "post", forbidden)
    monkeypatch.setattr(httpx, "get", forbidden)


@pytest.fixture
def budget(monkeypatch, tmp_path):
    assert tmp_path.drive.upper() == "D:"
    monkeypatch.setattr(llm, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(llm, "LEDGER", tmp_path / "spend.jsonl")
    monkeypatch.setattr(llm, "_LEDGER_LOCK", FileLock(str(tmp_path / "spend.lock")))
    monkeypatch.setattr(llm, "OPENROUTER_BUDGET_USD", 0.1)
    monkeypatch.setattr(llm, "secret", lambda _: "synthetic-key")
    monkeypatch.setattr(llm, "_pricing", lambda _: {
        "prompt": 0.0, "completion": 0.0, "request": 0.03,
    })
    return tmp_path


def response(data, status=200):
    return httpx.Response(
        status, request=httpx.Request("POST", llm.OPENROUTER_URL), content=json.dumps(data),
    )


def invoke(**kwargs):
    return llm.chat(MESSAGES, "test/model", tag="review", **kwargs)


def launch(root, mode, worker):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2] / "src")
    env["CONTEXTVOICE_DATA"] = str(root / "config")
    env["CONTEXTVOICE_ENV"] = str(root / "absent.env")
    env["OPENROUTER_API_KEY"] = "synthetic-key"
    return subprocess.Popen(
        [sys.executable, "-B", str(WORKER), str(root), mode, str(worker)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def collect(process):
    try:
        out, err = process.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        pytest.fail("process probe exceeded 20 seconds")
    assert process.returncode == 0, err
    return out.strip()


def test_windows_processes_share_spend_guard(budget):
    processes = [launch(budget, "normal", i) for i in range(4)]
    results = [collect(process) for process in processes]
    assert sorted(results) == ["accepted", "blocked", "blocked", "blocked"]
    assert len(list(budget.glob("dispatched-*"))) == 1
    assert llm.spent_usd() == pytest.approx(0.06)


def test_crash_after_dispatch_retains_reservation_and_releases_os_lock(budget):
    process = launch(budget, "crash", 0)
    try:
        out, err = process.communicate(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        pytest.fail("crash probe exceeded 20 seconds")
    assert process.returncode == 73, err
    assert (budget / "dispatched-0").exists()
    assert llm.spent_usd() == pytest.approx(0.06)
    assert collect(launch(budget, "normal", 1)) == "blocked"
    assert not (budget / "dispatched-1").exists()


def test_gpu_lock_excludes_process_and_releases_after_exception(budget, monkeypatch):
    monkeypatch.setattr(util, "_GPU_LOCK", FileLock(str(budget / "gpu.lock")))
    with pytest.raises(RuntimeError, match="synthetic"):
        with util.gpu_lock(timeout=1):
            assert collect(launch(budget, "gpu", 0)) == "blocked"
            raise RuntimeError("synthetic")
    assert collect(launch(budget, "gpu", 1)) == "acquired"


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_server_error_retains_reservation_and_blocks_retry(budget, monkeypatch, status):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response({"error": "failed"}, status))
    with pytest.raises(httpx.HTTPStatusError):
        invoke()
    assert llm.spent_usd() == pytest.approx(0.06)
    with pytest.raises(llm.BudgetExceeded):
        invoke()


@pytest.mark.parametrize("data", [None, {"error": {"code": 502}}, {"choices": []}])
def test_malformed_success_retains_reservation(budget, monkeypatch, data):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response(data))
    with pytest.raises((AttributeError, KeyError, IndexError)):
        invoke()
    assert llm.spent_usd() == pytest.approx(0.06)


@pytest.mark.parametrize("cost", [float("nan"), float("inf"), -0.01, "invalid"])
def test_invalid_reported_cost_retains_reservation(budget, monkeypatch, cost):
    # httpx's JSON encoder rejects NaN/Infinity, so construct the wire JSON explicitly.
    wire = json.dumps({"usage": {"cost": cost}, "choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(
        200, request=httpx.Request("POST", llm.OPENROUTER_URL), content=wire,
    ))
    with pytest.raises((llm.BudgetExceeded, ValueError)):
        invoke()
    assert llm.spent_usd() == pytest.approx(0.06)


def test_partial_ledger_write_fails_closed(budget):
    llm.LEDGER.write_text('{"cost_usd":0.06}\n{"cost_usd":', encoding="utf-8")
    with pytest.raises(llm.BudgetExceeded, match="corrupt"):
        invoke()


@pytest.mark.xfail(strict=True, reason="R1: config accepts a nonfinite global cap")
@pytest.mark.parametrize("cap", ["nan", "inf"])
def test_nonfinite_global_budget_rejected_at_import(budget, cap):
    env = dict(os.environ)
    env.update(CONTEXTVOICE_DATA=str(budget), CONTEXTVOICE_ENV=str(budget / "absent.env"),
               OPENROUTER_BUDGET_USD=cap)
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import contextvoice.config"],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode != 0, "invalid cap imported successfully"


@pytest.mark.xfail(strict=True, reason="R1: NaN makes every global spend comparison false")
def test_nan_cap_must_not_dispatch_paid_work(budget, monkeypatch):
    monkeypatch.setattr(llm, "OPENROUTER_BUDGET_USD", float("nan"))
    calls = []
    def post(*a, **k):
        calls.append(1)
        return response({"usage": {"cost": 0.06}, "choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(httpx, "post", post)
    try:
        invoke()
        invoke()
    except (llm.BudgetExceeded, ValueError):
        pass
    assert calls == [], f"invalid cap allowed {len(calls)} requests; ledger={llm.spent_usd()}"


@pytest.mark.xfail(strict=True, reason="R2: partial generation errors are returned as success")
def test_error_finish_reason_must_not_return_partial_transcript(budget, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **k: response({
        "usage": {"cost": 0.03},
        "choices": [{"message": {"content": "delete"}, "finish_reason": "error",
                     "error": {"code": 502, "message": "provider disconnected"}}],
    }))
    with pytest.raises(RuntimeError):
        invoke()
    assert llm.spent_usd() == pytest.approx(0.03)


@pytest.fixture
def pricing_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "RUNS_DIR", tmp_path)
    return tmp_path / "openrouter-pricing.json"


def test_fresh_public_pricing_cache_avoids_http(pricing_cache):
    pricing_cache.write_text(json.dumps([
        {"id": "test/model", "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    ]), encoding="utf-8")
    assert llm._pricing("test/model") == {"prompt": 1e-6, "completion": 2e-6, "request": 0.0}


@pytest.mark.parametrize("corrupt", [False, True])
def test_expired_or_corrupt_cache_refreshes_public_metadata(pricing_cache, monkeypatch, corrupt):
    stale = [{"id": "test/model", "pricing": {"request": "99"}}]
    pricing_cache.write_text("{" if corrupt else json.dumps(stale), encoding="utf-8")
    if not corrupt:
        os.utime(pricing_cache, (time.time() - 7200, time.time() - 7200))
    data = [{"id": "test/model", "pricing": {"request": "0.03"}}]
    calls = []
    def get(url, **kwargs):
        calls.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url), json={"data": data})
    monkeypatch.setattr(httpx, "get", get)
    assert llm._pricing("test/model")["request"] == 0.03
    assert calls == ["https://openrouter.ai/api/v1/models"]
    assert json.loads(pricing_cache.read_text()) == data


@pytest.mark.parametrize("model", ["missing/model", "openrouter/auto"])
def test_unknown_and_dynamic_prices_refused(pricing_cache, model):
    pricing_cache.write_text(json.dumps([
        {"id": "openrouter/auto", "pricing": {"prompt": "0.000001"}},
    ]), encoding="utf-8")
    with pytest.raises(llm.BudgetExceeded):
        llm._pricing(model)


def test_audio_pcm_channel_layouts_and_contiguity():
    pcm = np.arange(40, dtype=np.int16).reshape(20, 2) * 512
    expected = pcm.astype(np.float32).mean(axis=1) / 32768
    for source in (pcm, pcm.T):
        result = as_mono16k(source, 16000)
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == np.float32 and result.flags.c_contiguous
    np.testing.assert_array_equal(pcm, np.arange(40, dtype=np.int16).reshape(20, 2) * 512)


@pytest.mark.xfail(strict=True, reason="R3: channel-first layout heuristic fails on short chunks")
def test_short_channel_first_pcm_preserves_sample_count():
    pcm = np.full((2, 8), 16384, dtype=np.int16)
    np.testing.assert_array_equal(as_mono16k(pcm, 16000), np.full(8, 0.5, np.float32))


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.uint8, np.uint16])
def test_pcm_extrema_and_silence(dtype):
    info = np.iinfo(dtype)
    unsigned = info.min == 0
    midpoint = 2 ** (info.bits - 1)
    silence = midpoint if unsigned else 0
    result = as_mono16k(np.array([info.min, silence, info.max], dtype=dtype), 16000)
    np.testing.assert_allclose(result, [-1, 0, 1 - 1 / midpoint], atol=1e-7)


def test_windows_defaults_and_review_caches_are_on_data_drive():
    assert config.REPO_MAIN.is_absolute() and config.REPO_MAIN.name == "contextvoice"
    for path in (config.DATA_ROOT, config.MODELS_DIR, config.RUNS_DIR, config.LOCKS_DIR):
        assert path.is_absolute() and path.drive.upper() == "D:"
    for key in ("HF_HOME", "TORCH_HOME", "XDG_CACHE_HOME", "NUMBA_CACHE_DIR"):
        assert Path(os.environ[key]).drive.upper() == "D:"
