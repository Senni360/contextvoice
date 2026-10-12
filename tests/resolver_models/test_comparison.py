"""Offline regression coverage for fixed requests, cache integrity, and accounting."""

import importlib.util
import json
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from contextvoice import llm
from contextvoice.eval.metrics import score_text
from contextvoice.resolve.controls import LexicalConfig, choice_messages, lexical_rich
from contextvoice.resolve.resolver import Limits
from contextvoice.types import ContextBundle, Term

spec = importlib.util.spec_from_file_location(
    "resolver_model_compare",
    Path(__file__).resolve().parents[2] / "scripts/resolve_model_compare.py",
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refused(*args, **kwargs):
        pytest.fail("offline test attempted network")

    monkeypatch.setattr(httpx, "get", refused)
    monkeypatch.setattr(httpx, "post", refused)


@pytest.fixture
def case(monkeypatch):
    ctx = ContextBundle(terms=[Term("Claude", spoken_forms=["cloud"])])
    evidence = lexical_rich("ask cloud", ctx, config=LexicalConfig(literal_veto_patterns={}))
    limits = Limits(tag=runner.TAG, budget_usd=3, output_tokens=256, timeout=60)
    messages = choice_messages(evidence, ctx, limits)
    source = {
        "id": "one",
        "method": runner.METHODS[0],
        "group_id": "g",
        "family": "f",
        "split": "dev",
        "audio_sha256": "audio",
        "base": "ask cloud",
        "biased": "ask Claude",
    }
    plan = {"config": {"limits": asdict(limits)}, "fixed": "plan"}
    monkeypatch.setattr(runner, "ledger_rows", list)
    return source, evidence, ctx, messages, limits, plan


def test_every_paid_call_uses_shared_tag_and_cap(case, monkeypatch):
    source, evidence, ctx, messages, limits, plan = case
    observed = []

    def fake_chat(actual_messages, model, **kwargs):
        observed.append(kwargs)
        assert actual_messages == messages
        assert model == runner.MODELS[0]
        return llm.ChatResult('{"choices":[1]}', model, 0.01, 321, {"cost": 0.01})

    monkeypatch.setattr(llm, "chat", fake_chat)
    row = runner.infer(source, evidence, ctx, messages, runner.MODELS[0], limits, plan)
    assert row["text"] == "ask Claude"
    assert observed == [
        {
            "tag": "resolver-models",
            "temperature": 0,
            "max_tokens": 256,
            "json_mode": True,
            "timeout": 60,
            "budget_usd": 3,
        }
    ]
    assert not ({"reference", "target_terms", "split", "id"} & row["prompt_data"].keys())


@pytest.mark.parametrize(
    "raw", ["{}", '{"choices":[true]}', '{"choices":[99]}', '{"choices":[]}', "refusal"]
)
def test_invalid_schema_and_abstention_remain_scored(case, monkeypatch, raw):
    source, evidence, ctx, messages, limits, plan = case
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: llm.ChatResult(raw, a[1], 0.01, 10, {}))
    row = runner.infer(source, evidence, ctx, messages, runner.MODELS[0], limits, plan)
    assert row["status"] == "invalid_response_base_fallback"
    row["metrics"] = score_text("ask Claude", row["hypothesis"], ["Claude"], ["Claude"]).to_dict()
    result = runner.summary([row])[f"{runner.MODELS[0]}|{runner.METHODS[0]}"]
    assert result["clips"] == result["target_count"] == 1
    assert result["term_acc"] == 0 and result["wer"] == 0.5


def test_resume_keeps_original_latency_and_refuses_changed_cache(case, monkeypatch):
    source, evidence, ctx, messages, limits, plan = case
    monkeypatch.setattr(
        llm, "chat", lambda *a, **kw: llm.ChatResult('{"choices":[1]}', a[1], 0.01, 123, {})
    )
    row = runner.infer(source, evidence, ctx, messages, runner.MODELS[0], limits, plan)
    row["row_sha256"] = runner.object_hash(
        {k: v for k, v in row.items() if k != "reused_saved_call"}
    )
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: pytest.fail("cached call repeated"))
    reused = runner.infer(source, evidence, ctx, messages, runner.MODELS[0], limits, plan, row)
    assert reused["latency_ms"] == 123 and reused["reused_saved_call"]
    with pytest.raises(ValueError, match="request changed"):
        runner.infer(source, evidence, ctx, messages, runner.MODELS[1], limits, plan, row)
    row["text"] = "tampered"
    with pytest.raises(ValueError, match="result changed"):
        runner.infer(source, evidence, ctx, messages, runner.MODELS[0], limits, plan, row)


def test_budget_error_retains_reservation_and_base(case, monkeypatch):
    source, evidence, ctx, messages, limits, plan = case
    ledger = []
    monkeypatch.setattr(runner, "ledger_rows", lambda: list(ledger))

    def budget_call(*a, **kw):
        ledger.append({"request_id": "reserved", "cost_usd": 0.02, "status": "reserved"})
        raise llm.BudgetExceeded("possibly billed")

    monkeypatch.setattr(llm, "chat", budget_call)
    row = runner.infer(source, evidence, ctx, messages, runner.MODELS[0], limits, plan)
    assert row["cost_usd"] == 0.02 and row["ledger_statuses"] == ["reserved"]
    assert row["error"] == "BudgetExceeded" and row["hypothesis"] == source["base"]
    skipped = runner.infer(
        source,
        evidence,
        ctx,
        messages,
        runner.MODELS[0],
        limits,
        plan,
        skip="budget_stopped_base_fallback",
    )
    assert skipped["cost_usd"] == 0 and skipped["ledger_request_id"] is None


def test_availability_rejection_retained_with_zero_cost(case, monkeypatch):
    source, evidence, ctx, messages, limits, plan = case
    ledger = []
    monkeypatch.setattr(runner, "ledger_rows", lambda: list(ledger))

    def rejected(*args, **kwargs):
        ledger.extend(
            [
                {"request_id": "r", "cost_usd": 0.02, "status": "reserved"},
                {"request_id": "r", "cost_usd": -0.02, "status": "rejected"},
            ]
        )
        response = httpx.Response(404, request=httpx.Request("POST", "https://openrouter.ai"))
        raise httpx.HTTPStatusError(
            "private upstream text must not be saved", request=response.request, response=response
        )

    monkeypatch.setattr(llm, "chat", rejected)
    row = runner.infer(source, evidence, ctx, messages, runner.MODELS[1], limits, plan)
    assert row["http_status"] == 404 and row["cost_usd"] == 0
    assert "private upstream text" not in json.dumps(row)


def test_changed_frozen_data_refused_before_pricing(tmp_path, monkeypatch):
    target = tmp_path / "immutable.json"
    target.write_text("changed")
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "freeze.json").write_text(json.dumps({"source_hashes": {str(target): "original"}}))
    monkeypatch.setattr(
        llm, "_pricing", lambda *a: pytest.fail("pricing before provenance validation")
    )
    with pytest.raises(ValueError, match="frozen source changed"):
        runner.prepare(frozen, tmp_path / "out")


def test_summary_counts_failed_rows_and_micro_wer():
    common = {
        "model": runner.MODELS[0],
        "method": runner.METHODS[0],
        "cost_usd": 0,
        "latency_ms": None,
        "status": "model_unavailable_base_fallback",
        "base": "cloud",
        "hypothesis": "cloud",
    }
    rows = [
        {**common, "metrics": score_text("Claude", "cloud", ["Claude"], ["Claude"]).to_dict()},
        {
            **common,
            "metrics": score_text(
                "the cloud is over the house", "the Claude is over the house", [], ["Claude"]
            ).to_dict(),
            "status": "selected",
            "hypothesis": "the Claude is over the house",
            "latency_ms": 999,
            "reused_saved_call": True,
        },
    ]
    summary = runner.summary(rows)[f"{runner.MODELS[0]}|{runner.METHODS[0]}"]
    assert summary["clips"] == 2 and summary["term_acc"] == 0
    assert summary["negative_insertion_clips"] == 1 and summary["term_fa_per_clip"] == 0.5
    assert summary["wer"] == pytest.approx(2 / 7)
    assert summary["original_client_latency_median_ms"] == 999


def test_model_swap_preserves_frozen_decoding_settings():
    limits = Limits(tag="resolver-controls", budget_usd=2, output_tokens=256, timeout=60)
    freeze = {"config": {"limits": asdict(limits)}}
    swapped = asdict(runner.fixed_limits(freeze))
    original = asdict(limits)
    assert {k: v for k, v in swapped.items() if k not in ("tag", "budget_usd")} == {
        k: v for k, v in original.items() if k not in ("tag", "budget_usd")
    }
