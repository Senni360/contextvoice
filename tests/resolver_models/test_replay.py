"""The audit must replay schema failures as failures, without paid transport."""

import importlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from contextvoice import llm
from contextvoice.eval.metrics import score_text
from contextvoice.resolve.controls import (
    LexicalConfig,
    choice_messages,
    lexical_rich,
    resolve_choices,
)
from contextvoice.resolve.resolver import Limits
from contextvoice.types import ContextBundle, Term

scripts = str(Path(__file__).resolve().parents[2] / "scripts")
sys.path.insert(0, scripts)
try:
    audit = importlib.import_module("resolve_model_audit")
finally:
    sys.path.remove(scripts)


@pytest.mark.parametrize(
    "raw",
    ['{"choices":[1]}', '{"choices":[true]}', '```json\n{"choices":[1]}\n```', '{"choices":[]}'],
)
def test_replays_valid_and_invalid_raw_outputs(raw, monkeypatch):
    ctx = ContextBundle(terms=[Term("Claude", spoken_forms=["cloud"])])
    evidence = lexical_rich("ask cloud", ctx, config=LexicalConfig(literal_veto_patterns={}))
    limits = Limits(tag="resolver-models", budget_usd=3, output_tokens=256, timeout=60)
    saved = llm.ChatResult(raw, "anthropic/claude-sonnet-4.5", 0.01, 321, {"cost": 0.01})
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: saved)
    result = resolve_choices(evidence, ctx, saved.model, limits=limits)
    row = {
        **asdict(result),
        "model": saved.model,
        "hypothesis": result.text,
        "base": "ask cloud",
        "messages": choice_messages(evidence, ctx, limits),
    }
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: pytest.fail("audit repeated a paid call"))
    audit.replay_row(row, evidence, ctx, limits)
    row["status"] = "selected" if result.status != "selected" else "invalid_response_base_fallback"
    with pytest.raises(ValueError, match="replay mismatch"):
        audit.replay_row(row, evidence, ctx, limits)


def test_replay_detects_frozen_veto_bypass(monkeypatch):
    ctx = ContextBundle(terms=[Term("Clause", spoken_forms=["clause"])])
    evidence = lexical_rich("the contract clause", ctx)
    limits = Limits(tag="resolver-models", budget_usd=3)
    raw = '{"choices":[1]}'
    saved = llm.ChatResult(raw, "deepseek/deepseek-v3.2", 0.001, 100, {})
    monkeypatch.setattr(llm, "chat", lambda *a, **kw: saved)
    result = resolve_choices(evidence, ctx, saved.model, limits=limits)
    assert result.vetoed_terms == ["Clause"]
    row = {
        **asdict(result),
        "model": saved.model,
        "hypothesis": result.text,
        "base": "the contract clause",
    }
    audit.replay_row(row, evidence, ctx, limits)
    row["choices"] = [1]
    with pytest.raises(ValueError, match="choices"):
        audit.replay_row(row, evidence, ctx, limits)


def test_auth_target_available_despite_short_provider_span():
    ctx = ContextBundle(
        terms=[
            Term("Provider", spoken_forms=["provider"]),
            Term("AuthProvider", spoken_forms=["auth provider"]),
        ]
    )
    base = "Move off provider into the account module."
    evidence = lexical_rich(base, ctx)
    prompt = json.loads(choice_messages(evidence, ctx, Limits())[1]["content"])
    coverage = audit.target_options(base, prompt, ["AuthProvider"])
    assert coverage[0]["offered_at"][0]["option"] == 2
    assert coverage[0]["offered_at"][0]["heard"] == "provider"
    assert evidence.reconstruct([2]) == "Move off AuthProvider into the account module."


def test_fixed_protocol_must_precede_first_paid_reservation():
    plan = {"prepared_at": "2026-10-12T17:02:31+00:00"}
    ledger = [{"status": "reserved", "t": 1791824563}]
    assert audit.plan_precedes_calls(plan, ledger)["plan_precedes_all_paid_calls"]
    with pytest.raises(ValueError, match="did not precede"):
        audit.plan_precedes_calls({"prepared_at": "2026-10-12T18:00:00+00:00"}, ledger)


def test_ledger_provenance_rejects_wrong_model_or_usage():
    rows = [
        {
            "ledger_request_id": "r",
            "model": "deepseek/deepseek-v3.2",
            "status": "selected",
            "usage": {"cost": 0.001},
        }
    ]
    ledger = [
        {
            "request_id": "r",
            "model": "deepseek/deepseek-v3.2",
            "tag": "resolver-models",
            "status": "settled",
            "usage": {"cost": 0.001},
        }
    ]
    audit.verify_ledger_models(rows, ledger)
    ledger[0]["model"] = "anthropic/claude-sonnet-4.5"
    with pytest.raises(ValueError, match="model/tag"):
        audit.verify_ledger_models(rows, ledger)
    ledger[0]["model"] = rows[0]["model"]
    ledger[0]["usage"] = {"cost": 0.002}
    with pytest.raises(ValueError, match="usage"):
        audit.verify_ledger_models(rows, ledger)


def test_target_presence_does_not_imply_complete_phrase_repair():
    ctx = ContextBundle(terms=[Term("useState", spoken_forms=["use state"])])
    evidence = lexical_rich("Update U-State inside the search component.", ctx)
    assert evidence.rich.spans[0].heard == "State"
    output = evidence.reconstruct([1])
    assert output == "Update U-useState inside the search component."
    metrics = score_text(
        "Update useState inside the search component.", output, ["useState"], ["useState"]
    )
    assert metrics.target_hits == 1 and metrics.word_errors == 1
