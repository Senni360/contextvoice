"""The audit must replay schema failures as failures, without paid transport."""

import importlib
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from contextvoice import llm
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
