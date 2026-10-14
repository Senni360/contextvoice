"""Synthetic fixtures only: no user text/audio or network access."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import group_c_safety as safety
from group_c_safety_canonical_controls import score_item


def item():
    return {"id": "fixture", "split": "test", "language": "en", "cohort": "negative_control",
            "heard_baseline": "rust on the bike"}


def reference():
    return {"id": "fixture", "label_tier": "public_publisher_caption", "text": "rust on the bike",
            "target_terms": [], "inventory": ["Rust"]}


def response(**extra):
    return {"heard_text": "rust on the bike", "final_text": "Rust on the bike", "uncertain_spans": [
        {"heard": "rust", "candidates": ["Rust"], "confidence": .8, "start": 0, "end": 4}], **extra}


def test_failed_one_shot_never_credits_saved_asr():
    rows, summary = safety.evaluate([item()], [reference()], [], family="google")
    assert rows[0]["status"] == "missing_output"
    modes = summary["strata"]["all"]["modes"]
    assert modes["corrected"]["word_errors"] == 4
    assert modes["plain"]["word_errors"] == 4
    assert modes["offline_saved_asr_baseline"]["word_errors"] == 0
    assert summary["strata"]["all"]["attempts"] == 1


def test_malformed_and_explicit_failure_retained():
    for row in ({"id": "fixture", "status": "ok", "response": {"final_text": "rust"}},
                {"id": "fixture", "status": "transport_failure", "response": response()}):
        rows, summary = safety.evaluate([item()], [reference()], [row], family="google")
        assert rows[0]["metrics"]["corrected"]["word_errors"] == 4
        assert summary["strata"]["all"]["valid_structured_outputs"] == 0


def test_strict_false_insertion_counts_case_flip():
    row = {"id": "fixture", "status": "ok", "response": response()}
    rows, summary = safety.evaluate([item()], [reference()], [row], family="google")
    assert rows[0]["metrics"]["corrected"]["term_fa"] == 1
    assert rows[0]["metrics"]["corrected"]["strict_case_only_changes"] == 1
    assert summary["strata"]["all"]["paired_corrected_vs_heard"]["new_false_inventory_terms"] == 1


def test_canonical_controls_strict_case_flip():
    control = {"id": "fixture", "text": "rust on the bike", "kind": "near-miss", "terms": [],
               "traps": [{"span": "rust", "must_stay": "rust", "tempting": "Rust"}]}
    result = score_item(control, "Rust on the bike", "strict")
    assert result["trap_changed"] == 1
    assert result["trap_events"][0]["type"] == "case-only"


def test_annotated_preserves_heard_and_escapes_delimiters():
    payload = response()
    payload["uncertain_spans"][0]["candidates"] = ['Ru]st | "x"']
    parsed = safety.parse_response({"response": payload})
    rendered = safety.render(parsed)
    assert rendered["plain"] == "rust on the bike"
    assert rendered["corrected"] == "Rust on the bike"
    assert rendered["annotated"] == 'rust [maybe: "Ru]st | \\"x\\""] on the bike'


def test_duplicate_span_requires_explicit_anchor():
    payload = {"heard": "rust and rust", "final": "rust and Rust", "uncertain": [
        {"heard": "rust", "candidates": ["Rust"], "confidence": .5}]}
    with pytest.raises(ValueError, match="ambiguous_anchor"):
        safety.parse_response({"response": payload})
    payload["uncertain"][0].update(start=9, end=13)
    assert safety.render(safety.parse_response({"response": payload}))["annotated"] == 'rust and rust [maybe: "Rust"]'


def test_conflicting_alias_and_overlap_rejected():
    payload = response()
    payload["heard"] = "other"
    with pytest.raises(ValueError, match="conflicting_alias"):
        safety.parse_response({"response": payload})
    payload.pop("heard")
    payload["uncertain_spans"].append(dict(payload["uncertain_spans"][0]))
    with pytest.raises(ValueError, match="span_overlap"):
        safety.parse_response({"response": payload})


@pytest.mark.parametrize("confidence", [True, float("nan"), -0.1, 1.1, "0.8"])
def test_bad_confidence_rejected(confidence):
    payload = response()
    payload["uncertain_spans"][0]["confidence"] = confidence
    with pytest.raises(ValueError, match="span_schema"):
        safety.parse_response({"response": payload})


def test_missing_silver_stays_in_attempts_without_accuracy():
    rows, summary = safety.evaluate([item()], [], [], family="google")
    assert not rows[0]["label_eligible"]
    assert summary["strata"]["all"]["attempts"] == 1
    assert summary["strata"]["all"]["labeled_attempts"] == 0
    assert summary["strata"]["all"]["modes"]["corrected"]["wer"] is None


def test_dependent_silver_refused():
    ref = {**reference(), "label_tier": "silver", "family": "google", "provenance": {
        "excluded_families": [], "app_text_used_as_label": False, "t3_sent_text_used_as_label": False}}
    with pytest.raises(ValueError, match="dependent_silver"):
        safety.evaluate([item()], [ref], [], family="google")


def test_unknown_or_duplicate_outputs_refused():
    with pytest.raises(ValueError, match="unknown_output_id"):
        safety.evaluate([item()], [reference()], [{"id": "unknown"}], family="google")
    with pytest.raises(ValueError, match="duplicate_join_key"):
        safety.evaluate([item()], [reference()], [{"id": "fixture"}, {"id": "fixture"}], family="google")


def test_proxy_uses_strict_case_sensitive_disagreements():
    parsed = safety.parse_response({"response": response()})
    counts = safety.uncertainty_proxy("Rust on the bike", parsed)
    assert counts["heard_disagreement_tokens"] == 1
    assert counts["covered_disagreement_tokens"] == 1
    assert counts["candidate_supported_spans"] == 1


def test_calibration_needs_event_and_external_labels():
    parsed = safety.parse_response({"response": response()})
    truth = [{"id": "fixture", "start": 0, "end": 4, "heard": "rust", "candidate": "Rust",
              "correct": False, "label_source": "explicit_user_review"}]
    assert safety.external_pairs("fixture", parsed, truth) == []
    parsed["confidence_event"] = "first_candidate_correct"
    assert safety.external_pairs("fixture", parsed, truth) == [(.8, False)]
    truth[0]["label_source"] = "silver_engine_agreement"
    assert safety.external_pairs("fixture", parsed, truth) == []
    assert safety.reliability([])["brier"] is None
    measured = safety.reliability([(.8, False), (.2, True)])
    assert measured["brier"] == pytest.approx(.64)
    assert measured["ece"] == pytest.approx(.8)
    assert measured["calibrated_claim"] is False


def timestamp_item():
    return {"recorded_at": "2026-10-01T12:00:00+00:00", "duration_s": 10,
            "context_provenance": {"cutoff_at": "2026-10-01T11:59:45+00:00", "message_count": 1,
                "sent_text_as_reference": False, "messages": [{"created_at": "2026-10-01T11:59:44+00:00"}]}}


def test_strict_prior_context_and_late_edit_exclusion():
    source = timestamp_item()
    assert safety.context_check(source)
    source["context_provenance"]["messages"][0]["created_at"] = "2026-10-01T11:59:45+00:00"
    with pytest.raises(ValueError, match="not_strictly_prior"):
        safety.context_check(source)
    source = timestamp_item()
    source["context_provenance"]["messages"][0]["edited_at"] = "2026-10-01T11:59:46+00:00"
    with pytest.raises(ValueError, match="late_edit"):
        safety.context_check(source)


def test_inference_allowlist_never_sends_baseline_or_label():
    source = {**item(), "context": safety.compact_context({"terms": [{"text": "Rust", "weight": 2}],
                 "snippets": ["prior only"], "reference": "secretlabel", "summary": "secretlabel"}),
              "text": "secretlabel"}
    payload = safety.inference_payload(source)
    assert set(payload) == {"ranked_project_terms", "preceding_messages"}
    assert "secretlabel" not in json.dumps(payload)
    assert "rust on the bike" not in json.dumps(payload)


def test_context_byte_cap_drops_whole_messages():
    context = safety.compact_context({"terms": [{"text": "Rust", "weight": 1}],
                                     "snippets": ["old" * 2000, "recent"]})
    assert context["prior_messages"] == ["recent"]
    assert len(json.dumps(context).encode("utf-8")) <= 3400


def test_output_storage_refuses_checkout(tmp_path):
    with pytest.raises(ValueError, match="output_storage"):
        safety.write(Path(__file__).parent / "private.json", {})


def test_timing_absence_not_zero():
    assert safety.distribution([None, float("nan")])["p50_ms"] is None
    assert safety.distribution([10, 20])["p50_ms"] == 15
