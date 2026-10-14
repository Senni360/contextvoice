import importlib.util
from pathlib import Path


def runner():
    path = Path(__file__).resolve().parents[2] / "scripts" / "decision_typesafe_eval.py"
    spec = importlib.util.spec_from_file_location("typesafe_eval_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_failure_denominators_and_ambiguous_exclusion():
    module = runner()
    rows = [
        {"failed": False, "action": "ask", "expected_index": 1,
         "selected_index": 1, "selection_scores": [0.1, 0.9], "latency_ms": 10,
         "heard": "heard", "expected_text": "alternative",
         "typesafe_default_text": "heard", "provider_diagnostic_text": "alternative"},
        {"failed": True, "action": "keep", "expected_index": 0,
         "heard": "heard", "expected_text": "heard", "typesafe_default_text": "heard"},
        {"failed": False, "action": "keep", "expected_index": None,
         "selected_index": 0, "selection_scores": [0.5, 0.5], "latency_ms": 20},
    ]
    summary = module.summarize(rows)
    assert summary["n"] == 3 and summary["failures"] == 1
    assert summary["selection_correct"] == 1
    assert summary["selection_denominator_includes_failures"] == 2
    assert summary["brier_n_success_only"] == 1
    assert abs(summary["brier_alternative"] - 0.01) < 1e-10
    assert summary["s_gate"]["n"] == 0
    assert summary["typesafe_default"]["exact_correct"] == 1


def test_synthetic_language_strata_and_negatives():
    fixtures = runner().FIXTURES
    assert len(fixtures) == 16
    assert {item[4] for item in fixtures} == {"en", "nl", "nl_mixed"}
    assert sum(item[3] == 1 for item in fixtures) == 6
    assert sum(item[3] == 0 for item in fixtures) == 8
    assert sum(item[3] is None for item in fixtures) == 2
