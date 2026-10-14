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


def final_payload():
    return {"text": "useState and AuthProvider", "spans": [
        {"start": 0, "end": 8, "text": "useState", "heard": "use state",
         "candidates": ["use state", "useState"], "confidence": .8},
        {"start": 13, "end": 25, "text": "AuthProvider", "heard": "auth provider",
         "candidates": ["AuthProvider"], "confidence": .6}]}


def test_final_anchors_remap_two_variable_length_replacements():
    parsed = safety.parse_response({"response": final_payload()})
    assert parsed["heard_text"] == "use state and auth provider"
    assert [(s["start"], s["end"]) for s in parsed["uncertain_spans"]] == [(0, 9), (14, 27)]
    assert [parsed["heard_text"][s["start"]:s["end"]] for s in parsed["uncertain_spans"]] == ["use state", "auth provider"]
    rendered = safety.render(parsed)
    assert rendered["corrected"] == "useState and AuthProvider"
    assert rendered["annotated"] == 'use state [maybe: "use state" | "useState"] and auth provider [maybe: "AuthProvider"]'


def test_final_confidence_is_chosen_span_not_first_candidate():
    parsed = safety.parse_response({"response": final_payload()})
    assert parsed["confidence_event"] == "chosen_final_span_correct"
    truth = [{"id": "fixture", "start": 0, "end": 8, "heard": "use state",
              "candidate": "useState", "correct": True, "label_source": "explicit_user_review",
              "confidence_event": "chosen_final_span_correct", "anchor_source": "final_text"}]
    assert safety.external_pairs("fixture", parsed, truth) == [(.8, True)]
    truth[0]["candidate"] = "use state"
    assert safety.external_pairs("fixture", parsed, truth) == []
    truth[0]["candidate"] = "useState"
    truth[0]["confidence_event"] = "first_candidate_correct"
    assert safety.external_pairs("fixture", parsed, truth) == []


def test_final_schema_invalid_anchor_and_duplicate_json_rejected():
    payload = final_payload()
    payload["spans"][1]["start"] = 12
    with pytest.raises(ValueError):
        safety.parse_response({"response": payload})
    with pytest.raises(ValueError):
        safety.parse_response({"response": '{"text":"a","text":"b","spans":[]}'})


def test_nested_model_stop_to_parsed_latency():
    row = {"id": "fixture", "status": "ok", "response": {"text": "rust on the bike", "spans": []},
           "timings_ms": {"stop_to_parsed": 1234, "client": 1000}}
    rows, summary = safety.evaluate([item()], [reference()], [row], family="google")
    assert rows[0]["client_latency_ms"] == 1234
    assert summary["strata"]["all"]["client_latency"]["p50_ms"] == 1234


def test_public_meeting_policy_and_unknown_policy():
    known = {"record": {}, "provenance": {"context_policy": "Fixed task abstract/vocabulary plus ALL completed manually verified same-meeting turns ending <= clip start - 0.05s; names require prior mention."}}
    assert safety.public_context_check(known)["kind"] == "fixed_task_vocabulary_and_verified_previous_meeting_turns"
    known["provenance"]["context_policy"] = "unknown"
    with pytest.raises(ValueError, match="provenance_missing"):
        safety.public_context_check(known)
    with pytest.raises(ValueError, match="overlap"):
        safety.public_context_check({"record": {"start_s": 10, "context_prior_end_s": 11}})


def test_known_capped_private_collector_can_have_fewer_snippets():
    source = timestamp_item()
    provenance = source["context_provenance"]
    provenance.update(source="copied_t3_snapshot", status="inferred_prior_thread",
                      policy="latest_prior_user_within_30min_cutoff_timestamp_minus_duration_minus_5s",
                      message_count=8)
    provenance["messages"] *= 8
    assert safety.context_check(source, 7)
    provenance["source"] = "unknown"
    with pytest.raises(ValueError, match="snippet_provenance_mismatch"):
        safety.context_check(source, 7)
    provenance["source"] = "copied_t3_snapshot"
    with pytest.raises(ValueError, match="snippet_provenance_mismatch"):
        safety.context_check(source, 9)


def test_derived_multi_family_path_must_exclude_both_families():
    ref = {**reference(), "label_tier": "silver", "family": "google+openai", "provenance": {
        "excluded_families": ["google"], "app_text_used_as_label": False, "t3_sent_text_used_as_label": False}}
    with pytest.raises(ValueError, match="dependent_silver"):
        safety.evaluate([item()], [ref], [], family="google+openai")
    ref["provenance"]["excluded_families"].append("openai")
    _, summary = safety.evaluate([item()], [ref], [], family="google+openai")
    assert summary["strata"]["all"]["labeled_attempts"] == 1


def test_producer_mode_drift_is_not_silently_reinterpreted():
    row = {"id": "fixture", "status": "ok", "response": response(),
           "rendered": {"plain": "Rust on the bike", "corrected": "Rust on the bike"}}
    with pytest.raises(ValueError, match="producer_render_mismatch"):
        safety.evaluate([item()], [reference()], [row], family="google")


def test_successful_latency_separates_failure_elapsed_time():
    row = {"id": "fixture", "status": "transport_failure", "timings_ms": {"stop_to_parsed": 60000}}
    _, summary = safety.evaluate([item()], [reference()], [row], family="google")
    overall = summary["strata"]["all"]
    assert overall["client_latency"]["p50_ms"] == 60000
    assert overall["successful_client_latency"]["p50_ms"] is None


def test_caption_alignment_diagnostic_separate_from_formal_gold_calibration():
    parsed = safety.parse_response({"response": final_payload()})
    diagnostic = safety.chosen_alignment_proxy("useState and OtherProvider", parsed)
    assert diagnostic["pairs"] == [(.8, True), (.6, False)]
    result = safety.summarize_alignment_proxy([diagnostic], "caption")
    assert result["n"] == 2
    assert result["brier"] == pytest.approx(.2)
    assert result["ece"] == pytest.approx(.4)
    assert not result["formal_external_span_calibration"]
    assert not result["user_gold_calibration"]
    assert safety.reliability([])["n"] == 0


def test_chosen_span_elsewhere_does_not_override_corresponding_alignment():
    payload = {"text": "Rust on bike and rust on roof", "spans": [
        {"start": 0, "end": 4, "text": "Rust", "heard": "rust", "candidates": ["Rust"], "confidence": .9}]}
    parsed = safety.parse_response({"response": payload})
    diagnostic = safety.chosen_alignment_proxy("rust on bike and Rust on roof", parsed)
    assert diagnostic["pairs"] == [(.9, False)]


def test_all_equal_chosen_tokens_must_be_contiguous_in_reference():
    payload = {"text": "useState AuthProvider", "spans": [
        {"start": 0, "end": 21, "text": "useState AuthProvider", "heard": "use state auth provider",
         "candidates": ["useState AuthProvider"], "confidence": .7}]}
    diagnostic = safety.chosen_alignment_proxy("useState and AuthProvider", safety.parse_response({"response": payload}))
    assert diagnostic["pairs"] == [(.7, False)]


def test_annotation_coverage_keeps_unflagged_errors_and_missing_words():
    parsed = safety.parse_response({"response": {"text": "Rust on bike", "spans": []}})
    result = safety.final_disagreement_coverage("rust on the bike", parsed)
    assert result["final_disagreement_tokens"] == 1
    assert result["missing_reference_tokens"] == 1
    assert result["final_error_units_including_missing"] == 2
    assert result["unflagged_error_units_including_missing"] == 2
    assert safety.final_disagreement_coverage("rust on the bike", None)["final_error_units_including_missing"] == 4


def test_heard_anchors_not_invented_as_final_proxy_offsets():
    parsed = safety.parse_response({"response": response()})
    diagnostic = safety.chosen_alignment_proxy("Rust on the bike", parsed)
    assert diagnostic["eligible_spans"] == 0
    assert diagnostic["ineligible_spans"] == 1


def test_test_policy_must_match_dev_freeze_sources_and_params():
    policy = {"params": {"model": "fixture", "variant": "terms"}, "source_hashes": {"parser": "hash"}}
    frozen = {**policy, "split": "dev", "frozen_before_test": True}
    safety.validate_model_freeze(policy, frozen)
    for key, value in (("params", {"model": "fixture", "variant": "messages"}),
                       ("source_hashes", {"parser": "different"}), ("frozen_before_test", False)):
        with pytest.raises(ValueError, match="freeze_mismatch"):
            safety.validate_model_freeze(policy, {**frozen, key: value})


def test_missing_replay_comparison_cannot_select_policy(tmp_path, monkeypatch):
    monkeypatch.setattr(safety, "ROOT", tmp_path)
    comparison = safety.compare_private_dev(replay=True)
    assert comparison["complete_for_selection"] is False
    assert comparison["condition"] == "offline_exact_candidate_dedup_replay"
    assert all(r["completion"] == "not_available" for r in comparison["runs"].values())


def test_canonical_overlay_requires_exact_family_exclusion_and_consistency():
    overlay = {**reference(), "label_tier": "silver", "provenance": {
        "excluded_families": ["openai"], "app_text_used_as_label": False,
        "t3_sent_text_used_as_label": False, "agreement_families": 3,
        "source_engines": ["fixture-independent-asr"]}}
    assert safety.family_excluded_overlay([overlay], "fixture", "google") is None
    assert safety.family_excluded_overlay([overlay], "fixture", "openai")["text"] == "rust on the bike"
    with pytest.raises(ValueError, match="conflicting_family"):
        safety.family_excluded_overlay([overlay, {**overlay, "text": "different"}], "fixture", "openai")
    overlay["provenance"]["t3_sent_text_used_as_label"] = True
    with pytest.raises(ValueError, match="unverified_family"):
        safety.family_excluded_overlay([overlay], "fixture", "openai")


def test_final_offset_remap_handles_different_signed_length_deltas():
    payload = final_payload()
    payload["spans"][0]["heard"] = "use the state"  # +5 characters
    payload["spans"][1]["heard"] = "auth"  # -8 characters
    parsed = safety.parse_response({"response": payload})
    assert parsed["heard_text"] == "use the state and auth"
    assert [(s["start"], s["end"]) for s in parsed["uncertain_spans"]] == [(0, 13), (18, 22)]
    assert safety.render(parsed)["corrected"] == "useState and AuthProvider"


def test_candidate_oracle_is_separate_from_committed_false_insertions():
    parsed = safety.parse_response({"response": {"heard_text": "use state", "final_text": "use state",
        "uncertain_spans": [{"heard": "use state", "start": 0, "end": 9,
                             "candidates": ["useState", "Rust"], "confidence": .7}]}})
    result = safety.candidate_oracle("useState", ["useState"], ["useState", "Rust"], parsed)
    assert result["final_target_hits"] == 0
    assert result["final_or_valid_candidate_oracle_hits"] == 1
    assert result["candidate_false_inventory_suggestions"] == 1
    assert result["additional_false_inventory_suggestions_not_committed"] == 1


def test_failed_output_gets_no_raw_candidate_oracle_credit():
    result = safety.candidate_oracle("useState", ["useState"], ["Rust"], None)
    assert result["target_count"] == 1
    assert result["final_or_valid_candidate_oracle_hits"] == 0
    assert result["candidate_strings"] == 0
