"""Synthetic-only regression fixtures for corrected sprint evidence contracts."""

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "sprint3_review_contracts.py"
SPEC = importlib.util.spec_from_file_location("sprint3_review_contracts", SCRIPT)
review = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(review)


def item(**changes):
    row = {
        "id": "synthetic-fixture-a", "audio": "audio/a.wav", "source": "handy",
        "split": "dev", "date": "2026-10-01", "recorded_at": "2026-10-01T12:00:00Z",
        "label_tier": "pending_silver", "text": "", "reference_text": "",
        "original_text": "unchecked synthetic baseline", "target_terms": [],
        "transcription_text": "unchecked synthetic baseline", "post_processed_text": "synthetic post",
        "language": "en",
        "context_id": "fixture-context", "context_provenance": {"message_count": 0},
        "reference_provenance": {"source": "pending_silver"},
    }
    row.update(changes)
    return row


def silver(**changes):
    row = item(
        label_tier="silver", text="rename useState", reference_text="rename useState",
        target_terms=["useState"], reference_provenance={
            "source": "multi_engine_agreement", "source_engines": ["model/b", "model/c"],
            "engine_families": ["family/b", "family/c"], "agreement_policy": "exact_normalized",
            "excluded_engines": ["model/a"],
        },
    )
    row.update(changes)
    return row


def errors(fn, *args, **kwargs):
    findings = review.Findings()
    fn(*args, findings, **kwargs)
    return findings


def test_pending_baseline_is_not_a_reference():
    findings = errors(review.audit_manifest, [item()])
    assert not findings.errors and not findings.warnings
    assert findings.counts["label_pending_silver"] == 1


@pytest.mark.parametrize("changes", [
    {"reference_text": "unchecked synthetic output"},
    {"target_terms": ["useState"]},
])
def test_pending_label_cannot_be_scored(changes):
    assert "pending_label_has_scoring_reference" in errors(
        review.audit_label, item(**changes)
    ).errors


@pytest.mark.parametrize("label", ["near_gold", "app_silver", "t3_gold", ""])
def test_unsupported_label_tiers_fail(label):
    assert "label_tier_invalid" in errors(review.audit_label, item(label_tier=label)).errors


@pytest.mark.parametrize("origin", ["t3_sent", "sent_message", "sent_diff", "app_transcript"])
def test_unchecked_text_is_never_truth(origin):
    row = silver()
    row["reference_provenance"]["source"] = origin
    assert "unchecked_text_used_as_reference" in errors(review.audit_label, row).errors


def test_silver_multiple_arms_of_one_engine_are_not_independent():
    row = silver()
    row["reference_provenance"]["engine_families"] = ["family/b", "family/b"]
    assert "silver_engines_not_independent" in errors(review.audit_label, row).errors


def test_silver_missing_family_evidence_is_not_claimed_leakage():
    row = silver()
    del row["reference_provenance"]["engine_families"]
    findings = errors(review.audit_label, row)
    assert not findings.errors
    assert "silver_engine_family_evidence_missing" in findings.warnings


def test_silver_requires_two_engines():
    row = silver()
    row["reference_provenance"]["source_engines"] = ["model/b", "model/b"]
    assert "silver_requires_multiple_engines" in errors(review.audit_label, row).errors


def test_gold_requires_explicit_review():
    row = item(label_tier="gold", reference_text="user synthetic answer")
    assert "gold_requires_explicit_user_review" in errors(review.audit_label, row).errors
    row["reference_provenance"] = {
        "source": "review_pack", "explicit_user_review": True,
        "reviewed_at": "2026-10-14T18:00:00+02:00",
    }
    assert not errors(review.audit_label, row).errors


@pytest.mark.parametrize("when", ["2026-10-01T12:00:00Z", "2026-10-01T12:00:01Z"])
def test_equal_or_future_context_rejected(when):
    row = item(context_provenance={"latest_message_at": when})
    assert "context_not_strictly_prior" in errors(review.audit_context, row, {}).errors


def test_context_compares_actual_timezones():
    row = item(context_provenance={"latest_message_at": "2026-10-01T13:59:59+02:00"})
    assert not errors(review.audit_context, row, {}).errors


def test_nonempty_context_needs_timestamp_evidence():
    findings = errors(review.audit_context, item(), {"snippets": ["synthetic prior context"]})
    assert not findings.errors
    assert "prior_context_timestamp_evidence_missing" in findings.warnings


def test_date_holdout_overlap_and_chronology():
    later = item(id="fixture-b", audio="audio/b.wav", split="test")
    findings = errors(review.audit_manifest, [item(), later])
    assert "date_split_overlap" in findings.errors
    assert "test_dates_not_later_than_dev" in findings.errors
    later.update(recorded_at="2026-10-02T12:00:00Z", date="2026-10-02")
    assert not errors(review.audit_manifest, [item(), later]).errors


def test_manifest_uses_utc_date():
    row = item(recorded_at="2026-10-02T00:30:00+02:00", date="2026-10-02")
    assert "manifest_date_not_utc_recording_date" in errors(review.audit_manifest, [row]).errors


def test_duplicate_id_and_audio_detected():
    findings = errors(review.audit_manifest, [item(), item()])
    assert findings.errors["manifest_duplicate_id"] == 1
    assert findings.errors["manifest_duplicate_audio"] == 1


@pytest.mark.parametrize("source", ["synth-kokoro", "private61", "private-synthetic", "t3-synthetic"])
def test_private61_and_other_synthetic_are_distinct_from_real_voice(source):
    assert "synthetic_voice_in_real_corpus" in errors(
        review.audit_manifest, [item(source=source)]
    ).errors


def output(**changes):
    row = silver(
        arm="model/a-with-context", engine_id="model/a", status="ok", text="rename useState",
        client_latency_ms=1200, latency_scope="batch_upload_to_text",
        metrics={"reference_words": 2, "target_count": 1, "target_hits": 1},
    )
    row.update(changes)
    return row


def test_leave_one_out_never_scores_its_own_reference():
    assert not errors(review.audit_records, [output()]).errors
    row = output(engine_id="model/b")
    assert "silver_reference_contains_scored_engine" in errors(review.audit_records, [row]).errors


def test_leave_one_out_requires_two_remaining_engines():
    row = output()
    row["reference_provenance"]["source_engines"] = ["model/b"]
    assert "leave_one_out_reference_insufficient_engines" in errors(
        review.audit_records, [row]
    ).errors


def test_failed_items_stay_in_frozen_cohort_denominator():
    rows = [output(), output(id="fixture-failure", status="provider_error", fallback=True)]
    findings = errors(review.audit_records, rows,
                      expected_ids={"synthetic-fixture-a", "fixture-failure"})
    assert not findings.errors
    assert findings.counts["failed_output_rows"] == 1
    findings = errors(review.audit_records, rows[:1],
                      expected_ids={"synthetic-fixture-a", "fixture-failure"})
    assert findings.counts["missing_output_rows"] == 1
    assert "output_cohort_denominator_dropped" in findings.errors


def test_genuine_wrong_numbers_not_allowed_without_gold_even_zero():
    row = output(metrics={"genuine_wrong_changes": 0})
    assert "genuine_wrong_claim_without_gold" in errors(review.audit_records, [row]).errors


@pytest.mark.parametrize("latency", [-1, float("inf"), float("nan"), True, "1200"])
def test_invalid_latency_samples_fail(latency):
    assert "latency_invalid" in errors(
        review.audit_records, [output(client_latency_ms=latency)]
    ).errors


def test_batch_timing_cannot_be_relabelled_stop_to_editable():
    row = output(latency_scope="stop_to_editable", measurement_kind="component")
    assert "component_latency_claimed_as_stop_editable" in errors(
        review.audit_records, [row]
    ).errors


def test_draft_answer_is_not_gold_and_empty_review_pack_is_pending():
    pack = {"pack_id": "fixture", "clips": [{"id": "fixture-a"}]}
    reviews = {"pack_id": "fixture", "reviews": {
        "fixture-a": {"actual_said": "synthetic draft", "completed": False},
    }}
    findings = errors(review.audit_reviews, pack, reviews)
    assert findings.counts["draft_answers_not_gold"] == 1
    assert not findings.counts["completed_user_gold_answers"]
    assert "user_gold_pending" in findings.warnings
    reviews["reviews"]["fixture-a"]["completed"] = True
    assert errors(review.audit_reviews, pack, reviews).counts["completed_user_gold_answers"] == 1


@pytest.mark.parametrize("source", ["t3_sent", "sent_diff", "silver_agreement", "implicit_edit"])
def test_memory_rejects_every_unchecked_source(source):
    event = {"source": source, "action": "accept", "reviewed_at": "2026-10-14T16:00:00Z"}
    assert "memory_non_user_review_source" in errors(review.audit_memory, [event]).errors


@pytest.mark.parametrize("action", ["accept", "reject", "clear"])
def test_memory_explicit_review_actions(action):
    event = {"source": "review_panel", "action": action,
             "reviewed_at": "2026-10-14T16:00:00Z"}
    assert not errors(review.audit_memory, [event]).errors


def test_private_paths_cannot_escape_root(tmp_path, monkeypatch):
    monkeypatch.setattr(review, "PRIVATE_ROOT", tmp_path)
    assert review.private_path(str(tmp_path / "safe.json")).is_relative_to(tmp_path)
    with pytest.raises(ValueError, match="private_path_required"):
        review.private_path(str(tmp_path.parent / "unsafe.json"))
    assert review.contained(tmp_path, "../outside.wav") is None


def test_aggregate_report_never_contains_private_text_or_ids(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(review, "PRIVATE_ROOT", tmp_path)
    private_marker = "DO_NOT_EMIT_THIS_SYNTHETIC_PRIVATE_MARKER"
    rows = [item(id=private_marker, original_text=private_marker,
                 reference_text=private_marker)]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps(rows[0]), encoding="utf-8")
    result = tmp_path / "result.json"
    assert review.main(["--manifest", str(manifest), "--output", str(result)]) == 1
    assert private_marker not in result.read_text(encoding="utf-8")
    assert private_marker not in capsys.readouterr().out


def test_parse_exception_never_echoes_input(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(review, "PRIVATE_ROOT", tmp_path)
    path = tmp_path / "malformed.jsonl"
    marker = "PRIVATE_INPUT_FROM_PROVIDER_ERROR"
    path.write_text(marker, encoding="utf-8")
    assert review.main(["--records", str(path), "--output", str(tmp_path / "out.json")]) == 1
    stdout = capsys.readouterr().out
    assert marker not in stdout
    assert "private_evidence_read_or_write_failed" in stdout


def test_handy_raw_and_post_are_retained_as_separate_unchecked_baselines():
    row = item()
    del row["post_processed_text"]
    assert "handy_raw_post_baselines_not_separate" in errors(review.audit_manifest, [row]).errors
    assert not errors(review.audit_manifest, [item()]).errors


@pytest.mark.parametrize("language", ["nl", "mixed"])
def test_english_forced_dutch_is_not_a_term_miss(language):
    row = output(language=language, metadata={"language_hint": "en"})
    findings = errors(review.audit_records, [row])
    assert "dutch_or_mixed_clip_forced_english" in findings.errors
    assert "english_forced_dutch_scored_as_term_miss" in findings.errors
    row["metadata"]["language_hint"] = None
    assert not errors(review.audit_records, [row]).errors


def test_languages_and_context_coverage_are_reported_separately():
    rows = [item(), item(id="fixture-b", audio="audio/b.wav", language="nl")]
    findings = errors(review.audit_manifest, rows)
    assert findings.counts["language_en"] == 1
    assert findings.counts["language_nl"] == 1
    assert findings.counts["no_context_items"] == 2


def test_family_exclusion_handles_same_engine_other_arm_and_upstream_sources():
    row = output(engine_family="family/a", reference_exclude_families=["family/b"])
    row["reference_provenance"].update(
        agreeing_families=["family/b", "family/c"], excluded_families=["family/a"]
    )
    assert "silver_reference_contains_scored_or_upstream_family" in errors(
        review.audit_records, [row]
    ).errors


def test_context_conservative_cutoff_is_checked_not_only_recording_timestamp():
    row = item(context_provenance={"cutoff_at": "2026-10-01T11:59:30Z",
                                  "latest_message_at": "2026-10-01T11:59:31Z"})
    assert "context_not_strictly_prior" in errors(review.audit_context, row, {}).errors


def test_pack_forty_disagreements_and_five_controls_independent_of_confidence():
    clips = [{"id": str(i), "selection_reasons": ["easy_control_provisional"] if i < 5
              else ["engine_disagreement", "term_density"]} for i in range(40)]
    pack = {"pack_id": "fixture", "clips": clips,
            "selection_provenance": {"uses_silver_confidence": False}}
    reviews = {"pack_id": "fixture", "reviews": {}}
    findings = errors(review.audit_reviews, pack, reviews)
    assert findings.counts["review_pack_easy_controls"] == 5
    assert not findings.errors
    pack["selection_provenance"]["uses_silver_confidence"] = True
    assert "review_pack_selection_depends_on_silver_confidence" in errors(
        review.audit_reviews, pack, reviews
    ).errors


def test_actual_timing_intervals_limit_three_overlapping_clips():
    evidence = {"max_concurrent_clips": 3, "intervals": [
        {"started_at": "2026-10-14T16:00:00Z", "finished_at": "2026-10-14T16:00:02Z"}
        for _ in range(4)
    ]}
    assert "observed_timed_clip_concurrency_above_three" in errors(
        review.audit_timing, evidence
    ).errors


def test_batch_latency_wall_components_and_silver_gold_agreement_required():
    evidence = {"max_concurrent_clips": 1, "cloud_asr_measured": True,
                "wall_includes_http": True, "completed_gold_items": 1}
    findings = errors(review.audit_timing, evidence)
    assert "asr_wall_encoding_evidence_missing" in findings.warnings
    assert "asr_wall_upload_evidence_missing" in findings.warnings
    assert "silver_to_gold_agreement_missing" in findings.warnings


def test_agent_identifiers_never_count_as_transcript_wer():
    row = output(output_kind="agent_identifiers", text="useState\nAuthProvider")
    assert "agent_intent_scored_as_transcript_wer" in errors(review.audit_records, [row]).errors


def test_scored_rows_join_actual_upstream_family_identity():
    scored = output()
    source = {"id": scored["id"], "arm": scored["arm"], "engine_family": "family/b",
              "reference_exclude_families": ["family/b"]}
    scored["reference_provenance"].update(agreeing_families=["family/b", "family/c"],
                                          excluded_families=["family/a"])
    findings = errors(review.audit_records, [scored], source_rows=[source])
    assert "silver_reference_contains_scored_or_upstream_family" in findings.errors
