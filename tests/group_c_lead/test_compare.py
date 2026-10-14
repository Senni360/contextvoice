import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "group_c_compare", Path(__file__).parents[2] / "scripts/group_c_compare.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_case_sensitive_gain_loss_and_failure_denominators():
    items = [{"id": "a", "text": "use Rust", "target_terms": ["Rust"]},
             {"id": "b", "text": "call useState", "target_terms": ["useState"]}]
    baseline = {"a": {"text": "use rust"}, "b": {"text": "call useState"}}
    candidate = {"a": {"text": "use Rust", "status": "ok",
                        "timings_ms": {"stop_to_parsed": 100}},
                 "b": {"text": "call useState", "status": "invalid_json", "latency_ms": 200}}
    report = module.compare(items, candidate, baseline, {"a": ["Rust"], "b": ["useState"]})
    assert report["candidate"]["target_hits"] == 1
    assert report["candidate"]["target_count"] == 2
    assert report["candidate"]["word_errors"] == 2
    assert report["paired_target_gains"] == report["paired_target_losses"] == 1
    assert report["candidate_failures"] == 1
    assert report["candidate_valid_client_latency"]["n"] == 1
    assert report["candidate_valid_client_latency"]["p50_ms"] == 100
    assert report["candidate_all_attempt_latency"]["n"] == 2


def test_incomplete_or_duplicate_results_refused():
    with pytest.raises(ValueError):
        module.keyed([{"id": "a"}, {"id": "a"}])
    with pytest.raises(ValueError):
        module.compare([{"id": "a"}], {}, {}, {})
