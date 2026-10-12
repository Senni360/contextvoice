import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import noise_replay as replay


def row(uid, condition, errors=0, words=10, *, status="ok", method="plain"):
    return {
        "id": uid,
        "group_id": uid.rsplit("-", 1)[0],
        "condition": condition,
        "method": method,
        "status": status,
        "family": "family",
        "voice": "voice",
        "source": "synthetic",
        "noise_snr_db": None if condition == "clean" else 18,
        "split": "dev",
        "category": "negative",
        "hypothesis": "heard",
        "asr_confidence": 0.9,
        "phone_confidence": None,
        "missed_terms": [],
        "changed": False,
        "accepted_phonetic_spans": 0,
        "metrics": {
            "target_hits": 0,
            "target_count": 0,
            "word_errors": errors,
            "reference_words": words,
            "term_fa": 0,
            "false_terms": [],
        },
        "timings": {"historical_asr_ms": 5, "historical_phone_ms": None, "posthoc_cpu_ms": 1},
    }


def test_bootstrap_recomputes_micro_ratios_and_keeps_pairs():
    pairs = [
        (row("a-clean", "clean", 0, 1), row("a-noise", "noise", 1, 1)),
        (row("b-clean", "clean", 0, 9), row("b-noise", "noise", 0, 9)),
    ]
    result = replay.bootstrap(pairs, "wer", draws=200)
    assert result["delta_noise_minus_clean"] == pytest.approx(0.1)
    assert result == replay.bootstrap(pairs, "wer", draws=200)
    assert replay.bootstrap(pairs, "term_acc")["ci95"] is None


def test_missing_condition_preserves_failure_denominator():
    rows = [row("a-clean", "clean"), row("a-noise", "noise", status="missing_asr")]
    result = replay.summarize(rows, draws=20)
    assert result["coverage"]["plain"]["attempted_clips"] == 2
    assert result["coverage"]["plain"]["matched_pairs"] == 0
    assert result["coverage"]["plain"]["incomplete_pairs"] == 1
    assert result["cohorts"]["plain/method_matched"]["clean"]["clips"] == 0


def test_pipeline_refuses_fake_phone_fallback():
    config = SimpleNamespace(max_asr_confidence=0.65)
    with pytest.raises(ValueError, match="real acoustic phones required"):
        replay.pipeline({"text": "heard", "words": []}, None, None, "fusion", None, config)


def test_unknown_confidence_not_assumed():
    assert replay.confidence([]) is None
    assert replay.confidence([{"start": 0, "end": 1, "prob": float("nan")}]) is None


def test_noise_term_transitions_recorded():
    clean, noisy = row("x-clean", "clean"), row("x-noise", "noise")
    clean["missed_terms"] = ["AuthProvider"]
    noisy["missed_terms"] = ["useState"]
    noisy["metrics"]["false_terms"] = ["Claude"]
    change = replay.pair_changes(clean, noisy)
    assert change["new_missed_terms"] == ["useState"]
    assert change["recovered_terms"] == ["AuthProvider"]
    assert change["new_false_terms"] == ["Claude"]


def test_frozen_policy_requires_same_context(tmp_path):
    (tmp_path / "contexts").mkdir()
    (tmp_path / "contexts/project.json").write_text("{}")
    (tmp_path / "manifest.jsonl").write_text("manifest")
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "phase": "dev",
                "manifest_sha256": replay.sha256(tmp_path / "manifest.jsonl"),
                "context_sha256": {"project": "wrong"},
            }
        )
    )
    with pytest.raises(ValueError, match="context hash differs"):
        replay.frozen_backend(tmp_path / "missing_source", policy, tmp_path)
