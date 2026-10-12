"""Exercise the paid experiment's spending guard and durable reports offline."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from contextvoice.resolve import Limits, build_messages

_script = Path(__file__).resolve().parents[2] / "scripts" / "resolve_compare.py"
_spec = importlib.util.spec_from_file_location("resolver_compare", _script)
compare = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = compare
_spec.loader.exec_module(compare)


def test_tag_spend_ignores_other_workers_and_bad_rows(tmp_path, monkeypatch):
    ledger = tmp_path / "spend.jsonl"
    ledger.write_text(
        'invalid\n'
        '{"tag":"decoder","cost_usd":12}\n'
        '{"tag":"resolver","cost_usd":0.25}\n'
        '{"tag":"resolver","cost_usd":null}',
        encoding="utf-8")
    monkeypatch.setattr(compare.llm, "LEDGER", ledger)
    assert compare._spent() == .25


def test_reserve_includes_input_output_request_and_cache_prices():
    price = {"prompt": "0.000001", "completion": "0.000005",
             "input_cache_write": "0.000002", "request": "0.01"}
    value = compare._reserve([{"content": "hello"}], price, Limits(output_tokens=100))
    assert value == pytest.approx(((5 + 128) * .000002 + 100 * .000005 + .01) * 1.25 + .001)


def _setup(monkeypatch, tmp_path):
    ledger = tmp_path / "spend.jsonl"
    monkeypatch.setattr(compare.llm, "LEDGER", ledger)
    prices = {"prompt": "0.000001", "completion": "0.000001"}
    response = SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"data": [{"id": "test/cheap", "pricing": prices}]})
    monkeypatch.setattr(compare.httpx, "get", lambda *a, **kw: response)
    return ledger


def test_runner_records_outputs_and_empty_probe_without_network(tmp_path, monkeypatch):
    ledger = _setup(monkeypatch, tmp_path)
    expected = {build_messages(c.rich, c.ctx)[1]["content"].split(',"output_character_limit"')[0]:
                c.expected for c in compare.cases()}
    calls = []

    def chat(messages, model, **kwargs):
        assert kwargs["tag"] == "resolver"
        calls.append(model)
        key = messages[1]["content"].split(',"output_character_limit"')[0]
        output = expected[key]
        with ledger.open("a", encoding="utf-8") as f:
            f.write('{"tag":"resolver","cost_usd":0.0001}\n')
        return SimpleNamespace(text=json.dumps({"text": output}), cost_usd=.0001,
                               latency_ms=5, usage={})

    monkeypatch.setattr(compare.llm, "chat", chat)
    args = SimpleNamespace(models=["test/cheap"], output=tmp_path / "result.json",
                           cap=2, timeout=1, gpu_timeout=1)
    report = compare.run(args)
    assert len(calls) == 7  # Six nonempty cases plus the raw empty probe.
    assert len(report["rows"]) == 8
    assert all(row.get("exact") for row in report["rows"][:-1])
    assert report["rows"][-2]["model_calls"] == 0
    assert report["rows"][-1]["hallucinated"] is False
    assert json.loads(args.output.read_text(encoding="utf-8")) == report


def test_cap_stops_paid_calls_before_request(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)

    def chat(*args, **kwargs):
        pytest.fail("Over-budget model call")

    monkeypatch.setattr(compare.llm, "chat", chat)
    report = compare.run(SimpleNamespace(models=["test/cheap"], output=tmp_path / "result.json",
                                        cap=.0001, timeout=1, gpu_timeout=1))
    assert all(row["error"] == "BudgetExceeded" for row in report["rows"])


def test_raw_empty_probe_preserves_evidence_for_invalid_json(tmp_path, monkeypatch):
    _setup(monkeypatch, tmp_path)
    monkeypatch.setattr(compare.llm, "chat", lambda *a, **kw: SimpleNamespace(
        text="not JSON", cost_usd=.0001, latency_ms=42, usage={}))
    report = compare.run(SimpleNamespace(models=["test/cheap"], output=tmp_path / "result.json",
                                        cap=2, timeout=1, gpu_timeout=1))
    probe = report["rows"][-1]
    assert probe["error"] == "JSONDecodeError"
    assert probe["raw_response"] == "not JSON"
    assert probe["cost_usd"] == .0001
    assert probe["provider_latency_ms"] == 42
