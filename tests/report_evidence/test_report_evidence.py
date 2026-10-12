"""Offline checks for report timing scope and request deduplication."""

import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "report_evidence", Path(__file__).parents[2] / "scripts/report_evidence.py"
)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)


def test_empty_latency_stays_unmeasured():
    assert report.samples([None]) == {"count": 0, "p50": None, "p95": None}
    assert report.timing(report.samples([])) == "unmeasured/unmeasured; n=0"


def test_percentiles_use_real_samples_without_filling():
    result = report.samples([100, None, 500, float("nan")])
    assert result == {"count": 2, "p50": 300, "p95": 480}


def test_duplicate_replay_call_has_one_historical_sample(tmp_path):
    root = tmp_path / "runs"
    folder = root / "decoder-real"
    folder.mkdir(parents=True)
    metric = {
        "utterances": 2,
        "term_hits": 1,
        "term_targets": 2,
        "false_terms": 1,
        "term_fa_per_utterance": 0.5,
        "word_errors": 2,
        "reference_words": 10,
    }
    rows = [
        {
            "context_llm": {
                "latency_ms": latency,
                "chat_events": [{"key": "same-request", "historical_network_ms": 1200}],
            }
        }
        for latency in (1, 3)
    ]
    (folder / "pilot-phone-test-final.json").write_text(
        json.dumps({"summary": {"context_llm": metric}, "rows": rows}), encoding="utf-8"
    )
    lines, _ = report.supplemental(root)
    row = next(line for line in lines if " / context_llm |" in line)
    assert "R 2.00/2.90; n=2" in row
    assert "H 1200.00/1200.00; n=1" in row
    assert "1/2 | 1/0.5000 | 2/10" in row


def test_empty_acoustic_cohort_is_unmeasured_not_zero_rate(tmp_path):
    folder = tmp_path / "fusion-acoustic"
    folder.mkdir()
    metric = {
        "utterances": 0,
        "target_hits": 0,
        "target_count": 0,
        "false_terms": 0,
        "term_fa_per_utterance": None,
        "word_errors": 0,
        "reference_words": 0,
    }
    (folder / "partial.json").write_text(
        json.dumps({"groups": {"all": {"asr": metric}}}), encoding="utf-8"
    )
    lines, _ = report.supplemental(tmp_path)
    row = next(line for line in lines if "partial.json / all / asr" in line)
    assert "0/unmeasured" in row


def test_reported_median_without_samples_has_no_fabricated_p95(tmp_path):
    folder = tmp_path / "decoder-real"
    folder.mkdir()
    metric = {
        "utterances": 3,
        "term_hits": 0,
        "term_targets": 0,
        "false_terms": 0,
        "term_fa_per_utterance": 0,
        "word_errors": 0,
        "reference_words": 20,
        "median_stage_latency_ms": 25,
    }
    (folder / "pilot-phone-test-final.json").write_text(
        json.dumps({"summary": {"baseline": metric}, "rows": []}), encoding="utf-8"
    )
    lines, _ = report.supplemental(tmp_path)
    row = next(line for line in lines if " / baseline |" in line)
    assert "H 25.00/unmeasured; n=0" in row
