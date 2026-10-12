"""Offline adversarial checks for identity, scoring and TEST leakage."""

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "error_analysis_worker", Path(__file__).parents[2] / "scripts/error_analysis.py"
)
analysis = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analysis
SPEC.loader.exec_module(analysis)


def record(**changes):
    base = analysis.Record(
        "dev-1",
        "dev",
        "Use useState with JSON.",
        ("useState",),
        ("useState", "JSON", "Claude"),
        "Use use state with JSON and Claude.",
        "Use useState with JSON and Claude.",
        "audio-1",
        "context-1",
    )
    return replace(base, **changes)


@pytest.mark.parametrize(
    "text,term,expected",
    [
        ("useState", "useState", "exact"),
        ("usestate", "useState", "case_only"),
        ("use state", "useState", "orthography"),
        ("auth_provider", "AuthProvider", "orthography"),
        ("in fur input", "InferInput", "lexical_or_missing"),
        ("abuse state", "useState", "lexical_or_missing"),
        ("fooXts", "foo.ts", "lexical_or_missing"),
        ("cloud", "Claude", "lexical_or_missing"),
        ("C+", "C++", "lexical_or_missing"),
    ],
)
def test_literal_and_orthographic_categories(text, term, expected):
    assert analysis.error_kind(text, term) == expected


def test_new_false_terms_are_set_difference_from_same_base():
    r = record(
        output="Use useState with JSON and Claude and Rich.",
        context=("useState", "JSON", "Claude", "Rich"),
    )
    s = analysis.summarize([r])
    assert (s["false_terms"], s["preexisting_retained"], s["new_false_terms"]) == (2, 1, 1)
    assert s["new_exact_hits_by_base_error"] == {"orthography": 1}


def test_case_sensitive_false_term_is_reported_separately():
    s = analysis.summarize(
        [
            record(
                reference="Read the clause.",
                targets=(),
                context=("Clause",),
                base="Read the clause.",
                output="Read the Clause.",
            )
        ]
    )
    assert s["false_terms"] == s["false_case_only_reference"] == 1


def test_candidate_coverage_does_not_count_recovered_targets_as_misses():
    s = analysis.summarize([record(output="use state", candidates=("useState",))])
    assert s["candidate_audited_misses"] == 1
    assert s["candidate_absent_misses"] == 0
    s = analysis.summarize([record(output="use state", candidates=())])
    assert s["candidate_absent_misses"] == 1


def test_test_export_has_no_example_or_term_strings():
    secret = "HoldoutIdentifier"
    s = analysis.summarize(
        [
            record(
                id="heldout-example",
                split="test",
                reference=secret,
                targets=(secret,),
                context=(secret,),
                output="missing",
            )
        ]
    )
    raw = json.dumps(s)
    assert secret not in raw
    assert "heldout-example" not in raw
    assert s["dev_common_misses"] == []


def test_duplicate_and_mixed_split_denominators_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        analysis.summarize([record(), record()])
    with pytest.raises(ValueError, match="separate"):
        analysis.summarize([record(), record(id="other", split="test")])


@pytest.mark.parametrize(
    "field,value",
    [
        ("audio_hash", "different-audio"),
        ("reference", "different reference"),
        ("id", "different-id"),
        ("context_hash", "different-context"),
        ("targets", ("JSON",)),
        ("context", ("JSON",)),
    ],
)
def test_match_rejects_incompatible_record(field, value):
    with pytest.raises(ValueError, match="mismatch"):
        analysis.match_records(record(), replace(record(), **{field: value}))


def test_context_ablation_requires_explicit_context_change():
    analysis.match_records(
        record(), record(context=("JSON",), context_hash="other"), context_change=True
    )
    with pytest.raises(ValueError, match="audio hash"):
        analysis.match_records(record(audio_hash=None), record(audio_hash=None))


def test_source_hash_mismatch_is_fatal_and_snapshot_is_reproducible(tmp_path):
    source = tmp_path / "source.json"
    source.write_text('{"value": 1}', encoding="utf-8")
    e = analysis.Evidence(tmp_path / "evidence")
    sha = analysis.digest(source.read_bytes())
    assert e.verified(source, sha) == {"value": 1}
    snapshot = Path(e.sources[str(source)]["snapshot"])
    source.write_text('{"value": 2}', encoding="utf-8")
    assert json.loads(snapshot.read_text()) == {"value": 1}
    assert e.verified(source, sha) == {"value": 1}  # One invocation pins its first read.
    with pytest.raises(ValueError, match="hash mismatch"):
        analysis.Evidence(tmp_path / "new-evidence").verified(source, sha)


def test_missing_counterfactual_does_not_become_zero_new_false_terms():
    s = analysis.summarize([record(base=None, output="Claude")])
    assert s["false_terms"] == 1
    assert s["base_audited_rows"] == 0
    assert s["new_false_term_reference_kinds"] == {}


def test_negative_pairs_remain_two_clips_not_independent_requests():
    rows = [record(id="request-clean", targets=()), record(id="request-noise", targets=())]
    assert analysis.summarize(rows)["negative_rows"] == 2
    # Analysis deliberately reports clips; request independence is never inferred.


def test_invalid_target_reference_is_fatal():
    with pytest.raises(ValueError, match="absent from reference"):
        analysis.summarize([record(reference="No target here")])
