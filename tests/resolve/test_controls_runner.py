"""Offline checks of split freeze, fixed-inventory scoring, and latency accounting."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from contextvoice.eval.metrics import score_text

spec = importlib.util.spec_from_file_location(
    "resolver_controls_runner", Path(__file__).resolve().parents[2] / "scripts/resolve_controls.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_summary_uses_micro_wer_and_fixed_inventory():
    rows = []
    for method in runner.METHODS:
        rows += [
            {"method": method, "metrics": score_text("a cloud", "a Claude", [], ["Claude"]).to_dict(),
             "cost_usd": .001, "latency_ms": 100, "reused_saved_call": True},
            {"method": method, "metrics": score_text("ask Claude to review this", "ask Claude to review this", ["Claude"], ["Claude"]).to_dict(),
             "cost_usd": .002, "latency_ms": 200},
        ]
    result = runner.summary(rows)[runner.METHODS[0]]
    assert result["negative_insertion_rate"] == 1
    assert result["positive_hit_clips"] == 1 and result["term_acc"] == 1
    assert result["term_fa_total"] == 1 and result["term_fa_per_clip"] == .5
    assert result["wer"] == pytest.approx(1 / 7)
    assert result["cost_usd"] == .003
    assert result["recorded_original_client_latency_median_ms"] == 150
    assert "NOT fresh end-to-end" in result["latency_scope"]


def test_heldout_refuses_changed_frozen_source_before_calls(tmp_path, monkeypatch):
    root, output = tmp_path / "dataset", tmp_path / "out"
    root.mkdir()
    output.mkdir()
    (root / "metadata.jsonl").write_text('', encoding="utf-8")
    monkeypatch.setattr(runner, "source_hashes", lambda *a: {"source": "new-hash"})
    (output / "freeze.json").write_text(json.dumps({"source_hashes": {"source": "old-hash"}}))
    monkeypatch.setattr(sys, "argv", ["resolve_controls.py", "test", "--root", str(root), "--output", str(output)])
    monkeypatch.setattr(runner, "resolve_choices", lambda *a, **kw: pytest.fail("heldout call before freeze validation"))
    with pytest.raises(ValueError, match="changed after freeze"):
        runner.main()


def test_dev_cannot_be_reopened_after_freeze(tmp_path, monkeypatch):
    root, output = tmp_path / "dataset", tmp_path / "out"
    root.mkdir()
    output.mkdir()
    (root / "metadata.jsonl").write_text('', encoding="utf-8")
    (output / "freeze.json").write_text('{}', encoding="utf-8")
    monkeypatch.setattr(runner, "source_hashes", lambda *a: {})
    monkeypatch.setattr(sys, "argv", ["resolve_controls.py", "dev", "--root", str(root), "--output", str(output)])
    with pytest.raises(ValueError, match="forbidden after freeze"):
        runner.main()
