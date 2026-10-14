"""Offline bench harness contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contextvoice.bench.adapters import replay_predictions_jsonl, replay_wildcard_rows
from contextvoice.bench.aggregate import summarize_rows
from contextvoice.bench.compare import compare_summaries
from contextvoice.bench.io import config_hash
from contextvoice.bench.registry import load_eval_sets, load_methods


FIXTURES = Path(__file__).resolve().parents[1] / "eval" / "fixtures"


def test_registries_load():
    sets = load_eval_sets()
    methods = load_methods()
    assert "eval_fixture" in sets
    assert "predictions-jsonl" in methods or "wildcard-rows" in methods


def test_replay_fixture_predictions(tmp_path):
    eval_set = {"manifest": str(FIXTURES / "manifest.jsonl")}
    preds = tmp_path / "preds.jsonl"
    preds.write_text(
        json.dumps({"id": "fixture-1", "output_text": "rename useState in AuthProvider.tsx"})
        + "\n",
        encoding="utf-8",
    )
    rows, summary = replay_predictions_jsonl(eval_set, preds)
    assert summary["target_hits"] == 2
    assert summary["target_count"] == 2
    assert summary["term_acc"] == 1.0
    assert summary["wer_micro"] == 0.0


def test_summarize_and_compare():
    rows = [
        {
            "status": "ok",
            "metrics": {
                "target_hits": 2,
                "target_count": 2,
                "term_fa": 0,
                "word_errors": 1,
                "reference_words": 10,
            },
            "latency_ms": 100.0,
        },
        {
            "status": "ok",
            "metrics": {
                "target_hits": 1,
                "target_count": 2,
                "term_fa": 1,
                "word_errors": 2,
                "reference_words": 10,
            },
            "latency_ms": 200.0,
        },
    ]
    summary = summarize_rows(rows)
    assert summary["term_acc"] == 0.75
    assert summary["wer_micro"] == 0.15
    assert summary["latency_ms"]["count"] == 2
    other = dict(summary)
    other["term_acc"] = 0.8
    delta = compare_summaries(summary, other)["metrics"]["term_acc"]["delta"]
    assert delta == pytest.approx(0.05)


def test_config_hash_stable():
    a = config_hash({"method": "x", "split": "test"})
    b = config_hash({"split": "test", "method": "x"})
    assert a == b


@pytest.mark.skipif(
    not Path(r"D:/contextvoice-data/runs/s2-x-wildcard/round2/fresh-frozen-sol/rows.jsonl").exists(),
    reason="sprint 2 saved outputs not on this machine",
)
def test_replay_sprint2_fresh_sol_matches_report2():
    """Re-score saved generative Sol outputs; pooled metrics match REPORT2 / summary.json."""
    eval_set = {
        "manifest": r"D:/contextvoice-data/datasets/s2-hard-human-fresh-performance-v1/manifest.jsonl"
    }
    rows_path = Path(r"D:/contextvoice-data/runs/s2-x-wildcard/round2/fresh-frozen-sol/rows.jsonl")
    summary_path = Path(
        r"D:/contextvoice-data/runs/s2-x-wildcard/round2/fresh-frozen-sol/summary.json"
    )
    _, summary = replay_wildcard_rows(eval_set, rows_path, cohort="lexical", split="test")
    expected = json.loads(summary_path.read_text(encoding="utf-8"))["lexical"]
    assert summary["target_hits"] == expected["target_hits"]
    assert summary["target_count"] == expected["target_count"]
    assert summary["term_fa_total"] == expected["term_fa"]
    assert summary["wer_micro"] == pytest.approx(expected["wer"])
    assert summary["term_acc"] == pytest.approx(expected["term_acc"])
    # REPORT2 table: 225/237, FA 4, WER 3.92% — same micro pool as summary.json lexical slice.
