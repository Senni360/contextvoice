"""Offline protocol tests: framing cannot turn prose or bad indices into choices."""

import importlib
import sys
from pathlib import Path

import pytest

from contextvoice import llm
from contextvoice.resolve.controls import lexical_rich
from contextvoice.resolve.resolver import Limits
from contextvoice.types import ContextBundle, Term

scripts = str(Path(__file__).resolve().parents[2] / "scripts")
sys.path.insert(0, scripts)
try:
    compat = importlib.import_module("resolve_compat_replay")
finally:
    sys.path.remove(scripts)


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("paid transport forbidden"))
    ctx = ContextBundle(terms=[Term("Claude", spoken_forms=["cloud"])])
    evidence = lexical_rich("Do not ask cloud; keep everything else!", ctx)
    limits = Limits(output_tokens=256, timeout=60)
    return evidence, ctx, limits


@pytest.mark.parametrize("raw,frame", [
    ('{"choices":[1]}', "whole_json"),
    ('  { "choices": [1] }\n', "whole_json"),
    ('```json\n{"choices":[1]}\n```', "fenced_json"),
    ('```\n{"choices":[1]}\n```', "fenced_json"),
    ('Some explanation.\n\n{"choices":[1]}', "prose_terminal_json"),
    ('Some explanation.\n```json\n{"choices":[1]}\n```', "prose_fenced_json"),
])
def test_syntax_only_normalization_and_preserved_gaps(case, raw, frame):
    evidence, ctx, limits = case
    normalized, got = compat.normalize_frame(raw, evidence, limits)
    assert (normalized, got) == ('{"choices":[1]}', frame)
    row = {"raw": raw, "returned_model": compat.SONNET, "model": compat.SONNET,
           "cost_usd": 0.01, "latency_ms": 123, "usage": {}}
    result = compat.compatibility(row, evidence, ctx, limits)
    assert result["text"] == "Do not ask Claude; keep everything else!"
    assert result["choices"] == [1]


@pytest.mark.parametrize("raw", [
    "Choose Claude", "Option 1", '{"choices":["Claude"]}', '{"choices":["1"]}',
    '{"choices":[true]}', '{"choices":[1.0]}', '{"choices":[-1]}', '{"choices":[2]}',
    '{"choices":[]}', '{"choices":[1,0]}', '{"choices":1}', '[1]',
    '{"choices":[1],"explanation":"okay"}', '{"choices":[0],"choices":[1]}',
    '{"choices":[NaN]}', '{"choices":[Infinity]}', '{"choices":[1',
    '{"choices":[1]} trailing prose', 'Inline {"choices":[1]}',
    '```json\n{"choices":[1]}', '```python\n{"choices":[1]}\n```',
    '```json\n{"choices":[1]}\n```\nmore prose',
    '{"choices":[0]}\n{"choices":[1]}',
    'example {"choices":[0]}\n{"choices":[1]}',
    'analysis }\n{"choices":[1]}',
    '```text\nexample\n```\n```json\n{"choices":[1]}\n```',
    'Text\n```json\n{"choices":[1]}\n```\n{"choices":[0]}',
])
def test_rejects_ambiguous_partial_or_semantic_repairs(case, raw):
    evidence, ctx, limits = case
    with pytest.raises(compat.FrameError):
        compat.normalize_frame(raw, evidence, limits)
    row = {"raw": raw}
    result = compat.compatibility(row, evidence, ctx, limits)
    assert result["text"] == evidence.rich.base.text
    assert result["status"] == "compat_base_fallback"


def test_rejects_excessive_response_before_parse(case):
    evidence, _, limits = case
    with pytest.raises(compat.FrameError, match="response_bound"):
        compat.normalize_frame("x" * (limits.output_chars * 6 + 129), evidence, limits)


def test_retains_frozen_dev_veto(monkeypatch):
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("paid transport forbidden"))
    ctx = ContextBundle(terms=[Term("Clause", spoken_forms=["clause"])])
    evidence = lexical_rich("Do not edit the contract clause.", ctx)
    row = {"raw": 'explanation\n{"choices":[1]}', "returned_model": compat.SONNET,
           "model": compat.SONNET, "cost_usd": 0, "latency_ms": 1, "usage": {}}
    result = compat.compatibility(row, evidence, ctx, Limits())
    assert result["text"] == evidence.rich.base.text
    assert result["choices"] == [0]
    assert result["vetoed_terms"] == ["Clause"]


def test_negation_inside_slot_cannot_be_deleted(case):
    evidence, ctx, limits = case
    evidence.rich.base.text = "not cloud"
    evidence.ranges = [(0, 9)]
    evidence.rich.spans[0].heard = "not cloud"
    evidence.rich.spans[0].candidates[0].text = "not cloud"
    row = {"raw": '{"choices":[1]}', "returned_model": compat.SONNET,
           "model": compat.SONNET, "cost_usd": 0, "latency_ms": 1, "usage": {}}
    result = compat.compatibility(row, evidence, ctx, limits)
    assert result["frame"] == "negation_change"
    assert result["text"] == "not cloud"


def test_wrong_range_cannot_reconstruct(case):
    evidence, ctx, limits = case
    evidence.ranges = [(0, 4)]
    row = {"raw": '{"choices":[1]}', "returned_model": compat.SONNET,
           "model": compat.SONNET, "cost_usd": 0, "latency_ms": 1, "usage": {}}
    with pytest.raises(ValueError, match="invalid frozen range"):
        compat.compatibility(row, evidence, ctx, limits)


def test_missing_or_changed_protocol_refuses_test(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        compat.validate_repair(tmp_path)
    monkeypatch.setattr(compat, "inputs", lambda: {"cache": "unchanged"})
    monkeypatch.setattr(compat, "sources", lambda: {"script": "new"})
    compat.write_json(tmp_path / "repair-plan.json", {
        "version": compat.VERSION, "inputs": {"cache": "unchanged"},
        "sources": {"script": "old"},
    })
    with pytest.raises(ValueError, match="protocol/cache/source changed"):
        compat.validate_repair(tmp_path)


def test_changed_preregistered_dev_report_refuses_test(tmp_path, monkeypatch):
    monkeypatch.setattr(compat, "inputs", dict)
    monkeypatch.setattr(compat, "sources", dict)
    compat.write_json(tmp_path / "repair-plan.json", {
        "version": compat.VERSION, "inputs": {}, "sources": {},
        "dev_report_sha256": "old",
    })
    compat.write_json(tmp_path / "dev-compat-report.json", {"changed": True})
    with pytest.raises(ValueError, match="DEV report changed"):
        compat.validate_repair(tmp_path)
