import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pytest
from filelock import FileLock

from contextvoice import llm
from contextvoice.types import as_mono16k


def test_stereo_pcm_is_normalized_before_averaging():
    stereo = np.array([[16384, 16384], [-32768, -32768]], dtype=np.int16)
    np.testing.assert_allclose(as_mono16k(stereo, 16000), [0.5, -1.0])


def test_unsigned_pcm_midpoint_is_silence():
    np.testing.assert_allclose(as_mono16k(np.array([0, 128, 255], np.uint8), 16000),
                               [-1, 0, 127 / 128])


def test_channel_first_and_empty_audio():
    a = np.full((2, 100), 0.25, dtype=np.float32)
    np.testing.assert_allclose(as_mono16k(a, 16000), np.full(100, 0.25))
    assert as_mono16k(np.array([], dtype=np.float32), 44100).size == 0


@pytest.mark.parametrize("audio,sr", [(np.array([np.nan]), 16000), (np.zeros(10), 0),
                                    (np.zeros((2, 2, 2)), 16000)])
def test_invalid_audio_rejected(audio, sr):
    with pytest.raises(ValueError):
        as_mono16k(audio, sr)


@pytest.fixture
def budget(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "LEDGER", tmp_path / "spend.jsonl")
    monkeypatch.setattr(llm, "_LEDGER_LOCK", FileLock(str(tmp_path / "spend.lock")))
    monkeypatch.setattr(llm, "OPENROUTER_BUDGET_USD", 0.1)
    monkeypatch.setattr(llm, "secret", lambda _: "dummy-test-key")
    monkeypatch.setattr(llm, "_pricing", lambda _: {"prompt": 0.0, "completion": 0.0,
                                                  "request": 0.03})
    return tmp_path


def test_parallel_calls_cannot_pass_budget_together(budget, monkeypatch):
    calls = []

    def post(*args, **kwargs):
        calls.append(kwargs)
        return httpx.Response(200, request=httpx.Request("POST", llm.OPENROUTER_URL),
                              json={"usage": {"cost": 0.06},
                                    "choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(llm.httpx, "post", post)

    def attempt(_):
        try:
            return llm.chat([{"role": "user", "content": "hello"}], "test/model", tag="test")
        except llm.BudgetExceeded:
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(attempt, range(4)))
    assert len(calls) == 1
    assert sum(r is not None for r in results) == 1
    assert llm.spent_usd() == pytest.approx(0.06)
    assert calls[0]["json"]["provider"]["max_price"]["request"] == 0.06


def test_timeout_keeps_conservative_reservation(budget, monkeypatch):
    def post(*args, **kwargs):
        raise httpx.ReadTimeout("synthetic timeout")

    monkeypatch.setattr(llm.httpx, "post", post)
    with pytest.raises(httpx.ReadTimeout):
        llm.chat([{"role": "user", "content": "hello"}], "test/model", tag="test")
    assert llm.spent_usd() == pytest.approx(0.06)


def test_missing_usage_is_not_free(budget, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: httpx.Response(
        200, request=httpx.Request("POST", llm.OPENROUTER_URL),
        json={"choices": [{"message": {"content": "ok"}}]}))
    result = llm.chat([{"role": "user", "content": "hello"}], "test/model", tag="test")
    assert result.cost_usd == pytest.approx(0.06)
    assert llm.spent_usd() == pytest.approx(0.06)


def test_corrupt_ledger_refuses_paid_work(budget):
    llm.LEDGER.write_text('{"cost_usd":NaN}\n', encoding="utf-8")
    with pytest.raises(llm.BudgetExceeded):
        llm.chat([{"role": "user", "content": "hello"}], "test/model", tag="test")


def test_per_tag_budget_checked_before_dispatch(budget, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: pytest.fail("should not dispatch"))
    with pytest.raises(llm.BudgetExceeded):
        llm.chat([{"role": "user", "content": "hello"}], "test/model", tag="test", budget_usd=0.01)


def test_explicit_rejection_refunds_reservation(budget, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **k: httpx.Response(
        400, request=httpx.Request("POST", llm.OPENROUTER_URL), json={"error": "bad request"}))
    with pytest.raises(httpx.HTTPStatusError):
        llm.chat([{"role": "user", "content": "hello"}], "test/model", tag="test")
    assert llm.spent_usd() == 0
    assert len([json.loads(line) for line in llm.LEDGER.read_text().splitlines()]) == 2
