"""Adversarial public fixtures for denominators, independence and timing scope."""

import pytest

from contextvoice.group_a.eval.scoring import label_reason, score_outputs


def case(item_id="clip", **extra):
    return {
        "id": item_id,
        "reference": "rename useState in AuthProvider",
        "target_terms": ["useState", "AuthProvider"],
        "inventory": ["useState", "AuthProvider", "Redux"],
        "inventory_complete": True,
        "label_tier": "public_caption",
        "split": "test",
        "cohort": "lexical",
        "language": "en",
        **extra,
    }


def output(item_id="clip", text="rename useState in AuthProvider", **extra):
    return {
        "id": item_id,
        "arm": "local",
        "text": text,
        "status": "ok",
        "engine_family": "whisper",
        "reference_exclude_families": [],
        **extra,
    }


def test_scheduled_missing_and_failed_denominators():
    summary, _ = score_outputs(
        [case("a"), case("b"), case("c")], [output("a"), output("b", None, status="failed")]
    )
    result = summary["arms"]["local"]
    assert (result["target_hits"], result["target_count"], result["term_acc"]) == (2, 6, 1 / 3)
    assert result["reference_words"] == 12
    assert result["word_errors"] == 8
    assert result["wer"] == 2 / 3
    assert result["statuses"] == {"ok": 1, "failed": 1, "missing": 1}
    assert result["fa_unknown_rows"] == 2 and result["term_fa"] is None


def test_partial_retains_text_and_marks_fa_unknown():
    summary, _ = score_outputs([case()], [output(text="rename useState Redux", status="partial")])
    result = summary["arms"]["local"]
    assert (result["target_hits"], result["target_count"]) == (1, 2)
    assert result["term_fa_observed"] == 1
    assert result["term_fa"] is None
    assert result["fa_unknown_rows"] == 1


def test_failed_with_real_fallback_preserves_fa_and_targets():
    summary, _ = score_outputs(
        [case()], [output(text="rename useState in AuthProvider Redux", status="fallback")]
    )
    result = summary["arms"]["local"]
    assert (result["target_hits"], result["term_fa"], result["word_errors"]) == (2, 1, 1)


def test_literal_case_boundary_and_distinct_target_presence():
    summary, _ = score_outputs(
        [case(target_terms=["useState", "useState", "AuthProvider"])],
        [output(text="useStateful AuthProvider Redux Redux")],
    )
    result = summary["arms"]["local"]
    assert (result["target_hits"], result["target_count"], result["term_fa"]) == (1, 2, 1)


def silver_case(**extra):
    return case(
        label_tier="silver",
        provenance={
            "app_text_used_as_label": False,
            "t3_sent_text_used_as_label": False,
            "available_families": ["google", "openai", "elevenlabs"],
            "agreeing_families": ["google", "openai"],
        },
        **extra,
    )


def test_silver_excludes_label_source_family_even_if_it_did_not_agree():
    assert (
        label_reason(silver_case(), output(engine_family="elevenlabs")) == "circular_engine_family"
    )
    assert (
        label_reason(silver_case(), output(reference_exclude_families=["google"]))
        == "circular_engine_family"
    )
    assert label_reason(silver_case(), output()) == "circular_engine_family"
    assert label_reason(silver_case(), output(engine_family="independent-test")) is None


def test_parakeet_family_alias_cannot_evade_nvidia_vote_exclusion():
    row = silver_case()
    row["provenance"]["available_families"].append("nvidia")
    assert label_reason(row, output(engine_family="parakeet")) == "circular_engine_family"


def test_pseudo_label_and_missing_provenance_cannot_score():
    row = silver_case()
    row["provenance"]["app_text_used_as_label"] = True
    assert label_reason(row, output()) == "circular_or_unverified_pseudo_label"
    assert label_reason(case(label_tier="gold", provenance={}), output()) == "unverified_gold"
    assert label_reason(case(label_tier="pending_silver"), output()) == "no_independent_label"
    assert (
        label_reason(silver_case(), output(engine_family="unknown")) == "missing_engine_provenance"
    )


def test_english_forced_dutch_excluded_but_counted():
    summary, _ = score_outputs([case(language="nl")], [output(english_forced=True)])
    result = summary["arms"]["local"]
    assert result["scheduled_clips"] == 1 and result["scored_clips"] == 0
    assert result["target_count"] == 0 and result["term_acc"] is None
    assert result["label_exclusions"] == {"english_forced_language_unsupported": 1}


def test_latency_devices_scopes_populations_not_mixed():
    outputs = [
        output("a", latency={"warm": True, "warm_ms": 10, "scope": "decode", "device": "RTX3060"}),
        output(
            "b",
            None,
            status="failed",
            latency={"warm": True, "warm_ms": 110, "scope": "decode", "device": "RTX3060"},
        ),
        output("c", latency={"warm": True, "warm_ms": 900, "scope": "local_asr", "device": "CPU"}),
        output(
            "d", latency={"warm": False, "warm_ms": 9000, "scope": "decode", "device": "RTX3060"}
        ),
    ]
    summary, _ = score_outputs([case(x) for x in "abcd"], outputs)
    result = summary["arms"]["local"]
    groups = {(r["scope"], r["device"], r["population"]): r for r in result["warm_latency_ms"]}
    all_attempts = groups[("decode", "RTX3060", "all_measured_attempts")]
    assert (all_attempts["n"], all_attempts["p50"], all_attempts["p95"]) == (2, 60, 105)
    assert groups[("decode", "RTX3060", "complete_outputs")]["p50"] == 10
    assert result["latency_unmeasured_or_invalid_clips"] == 1


@pytest.mark.parametrize("value", [True, -1, float("inf"), float("nan"), "100"])
def test_invalid_latency_values_not_reported(value):
    summary, _ = score_outputs(
        [case()],
        [output(latency={"warm": True, "warm_ms": value, "scope": "decode", "device": "RTX3060"})],
    )
    assert summary["arms"]["local"]["warm_latency_ms"] == []


def test_conflicting_retry_rejected_instead_of_best_output():
    with pytest.raises(ValueError, match="conflicting_duplicate_output"):
        score_outputs([case()], [output(), output(text="wrong")])


def test_missing_arm_explicitly_scheduled():
    summary, _ = score_outputs([case()], [], arms=["not-run"])
    result = summary["arms"]["not-run"]
    assert result["statuses"] == {"missing": 1}
    assert result["target_count"] == 2 and result["term_acc"] == 0


def test_missing_fa_inventory_is_unmeasured_not_zero():
    summary, _ = score_outputs([case(inventory=[], inventory_complete=False)], [output()])
    assert summary["arms"]["local"]["term_fa"] is None
    assert summary["arms"]["local"]["fa_inventory_unknown_rows"] == 1


def test_reference_error_payload_is_redacted():
    with pytest.raises(ValueError) as error:
        score_outputs([case(target_terms=["SECRET_FIXTURE"])], [output()])
    assert str(error.value) == "invalid_reference_or_term_inventory"


def test_cohorts_and_languages_separate():
    summary, _ = score_outputs(
        [case("a"), case("b", cohort="negative_control", language="nl")], [output("a"), output("b")]
    )
    assert set(summary["arms"]["local"]["strata"]) == {
        "test:lexical:en",
        "test:negative_control:nl",
    }
