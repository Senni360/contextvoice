"""Metrics/provenance regressions; fixtures contain public made-up text only."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from contextvoice.resolve.incremental import IncrementalConfig

spec = importlib.util.spec_from_file_location("latency_fast_benchmark", Path(__file__).parents[2] / "scripts" / "latency_fast_benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def fake_chat(messages, *args, **kwargs):
    return SimpleNamespace(text=json.dumps({"tail": json.loads(messages[-1]["content"])["tail"]}),
                           usage={}, cost_usd=0, request_latency_ms=1, provider="fixture", model="fixture")


def test_silver_excludes_scored_and_upstream_families(monkeypatch):
    monkeypatch.setattr("contextvoice.resolve.incremental.llm.chat", fake_chat)
    case = benchmark.synthetic_cases()[0]
    case.update(label_tier="silver", input_family="whisper",
                reference_provenance={"agreeing_families": ["openai", "elevenlabs"]})
    row = benchmark.run_case(case, IncrementalConfig(model="openai/gpt-6-luna"), "batch", 12)
    assert row["scoreable"] is False
    assert set(row["reference_exclude_families"]) == {"openai", "whisper"}
    case["reference_provenance"] = {"agreeing_families": ["microsoft", "elevenlabs"]}
    assert benchmark.run_case(case, IncrementalConfig(model="openai/gpt-6-luna"), "batch", 12)["scoreable"] is True
    case["reference_provenance"] = {"agreeing_families": ["whisper", "elevenlabs"]}
    assert benchmark.run_case(case, IncrementalConfig(model="openai/gpt-6-luna"), "batch", 12)["scoreable"] is False


def test_unchecked_baseline_is_not_scored(monkeypatch):
    monkeypatch.setattr("contextvoice.resolve.incremental.llm.chat", fake_chat)
    case = benchmark.synthetic_cases()[0]
    case.update(label_tier="pending_silver")
    row = benchmark.run_case(case, IncrementalConfig(), "batch", 12)
    assert row["scoreable"] is False
    assert row["metrics"]["reference_words"] is None
    assert row["derived"] is True
    assert row["reference_vote"] is False


def test_dutch_and_english_metrics_are_separate(monkeypatch):
    monkeypatch.setattr("contextvoice.resolve.incremental.llm.chat", fake_chat)
    cases = benchmark.synthetic_cases()
    rows = [benchmark.run_case(cases[i], IncrementalConfig(), "batch", 12) for i in [0, 7]]
    summary = benchmark.summarize(rows)
    assert set(summary["language_strata"]) == {"en", "nl"}
    assert next(iter(summary["language_strata"]["nl"].values()))["term_total"] == 0
    assert rows[1]["metadata"]["language_forced"] is False
