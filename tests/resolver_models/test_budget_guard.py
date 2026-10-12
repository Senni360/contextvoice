"""Exercise the actual shared client with an isolated ledger and fake transport."""

import json

import httpx
import pytest
from filelock import FileLock

from contextvoice import llm


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "LEDGER", tmp_path / "spend.jsonl")
    monkeypatch.setattr(llm, "_LEDGER_LOCK", FileLock(str(tmp_path / "spend.lock")))
    monkeypatch.setattr(llm, "OPENROUTER_BUDGET_USD", 20)
    monkeypatch.setattr(llm, "secret", lambda name: "offline-test-placeholder")
    monkeypatch.setattr(
        llm,
        "_pricing",
        lambda model: {
            "prompt": 0.0003,
            "completion": 0.0003,
            "request": 0,
        },
    )
    monkeypatch.setattr(
        httpx, "get", lambda *a, **kw: pytest.fail("public pricing network attempted")
    )
    return tmp_path


def call():
    return llm.chat(
        [{"role": "user", "content": "JSON choices"}],
        "offline/fixed-model",
        tag="resolver-models",
        budget_usd=3,
        max_tokens=256,
    )


def test_actual_three_dollar_tag_cap_prevents_dispatch(isolated, monkeypatch):
    calls = []

    def transport(url, **kwargs):
        calls.append(kwargs["json"])
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "model": "offline/fixed-model",
                "choices": [{"message": {"content": '{"choices":[0]}'}}],
                "usage": {"cost": 0.5},
            },
        )

    monkeypatch.setattr(httpx, "post", transport)
    for _ in range(5):
        call()
    with pytest.raises(llm.BudgetExceeded, match="Tag resolver-models budget"):
        call()
    assert len(calls) == 5 and llm.spent_usd() == pytest.approx(2.5)
    rows = [json.loads(line) for line in llm.LEDGER.read_text().splitlines()]
    assert all(row["tag"] == "resolver-models" for row in rows)
    assert [r["status"] for r in rows] == ["reserved", "settled"] * 5
    assert all(body["provider"]["max_price"]["prompt"] == 600 for body in calls)


def test_other_tags_count_toward_global_twenty_cap(isolated, monkeypatch):
    llm.LEDGER.write_text(json.dumps({"tag": "other-worker", "cost_usd": 19.5}) + "\n")
    monkeypatch.setattr(
        httpx, "post", lambda *a, **kw: pytest.fail("global cap did not stop dispatch")
    )
    with pytest.raises(llm.BudgetExceeded, match="OpenRouter budget"):
        call()


def test_timeout_reservation_is_not_free_on_resume(isolated, monkeypatch):
    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("offline timeout")

    monkeypatch.setattr(httpx, "post", timeout)
    for _ in range(3):
        with pytest.raises(httpx.ReadTimeout):
            call()
    spent = llm.spent_usd()
    assert 2 < spent < 3
    with pytest.raises(llm.BudgetExceeded, match="Tag resolver-models budget"):
        call()
    assert llm.spent_usd() == spent
    assert all(
        json.loads(line)["status"] == "reserved" for line in llm.LEDGER.read_text().splitlines()
    )


def test_corrupt_ledger_blocks_untracked_paid_dispatch(isolated, monkeypatch):
    llm.LEDGER.write_text('{"cost_usd":NaN}\n')
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("corrupt ledger dispatched"))
    with pytest.raises(llm.BudgetExceeded, match="ledger is corrupt"):
        call()
