import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

from contextvoice.types import ContextBundle, Term

_SPEC = importlib.util.spec_from_file_location(
    "lexicon_coverage", Path(__file__).resolve().parents[2] / "scripts/lexicon_coverage.py"
)
coverage = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(coverage)


def test_unchecked_baselines_are_not_references():
    reference = {"label_tier": "pending_silver", "target_terms": ["CurrentSentThing"]}
    assert coverage.reference_targets(reference, {}, "silver") is None
    assert coverage.reference_targets(reference, {}, "none") is None


def test_silver_requires_two_independent_families_excluding_scored_engine():
    reference = {
        "label_tier": "silver",
        "target_terms": ["useState"],
        "provenance": {"source_families": ["openai", "microsoft"]},
    }
    assert coverage.reference_targets(reference, {"engine_family": "google"}, "silver") == [
        "useState"
    ]
    assert coverage.reference_targets(reference, {"engine_family": "openai"}, "silver") is None
    assert (
        coverage.reference_targets(
            reference,
            {"engine_family": "google", "reference_exclude_families": ["microsoft"]},
            "silver",
        )
        is None
    )
    reference["provenance"]["source_families"] = ["openai"]
    assert coverage.reference_targets(reference, {"engine_family": "google"}, "silver") is None


def test_user_gold_requires_explicit_review_provenance():
    reference = {"label_tier": "gold", "target_terms": ["useState"]}
    assert coverage.reference_targets(reference, {}, "user-gold") is None
    reference["provenance"] = {"explicit_user_review": True}
    assert coverage.reference_targets(reference, {}, "user-gold") == ["useState"]


def test_u_overlay_agreeing_family_contract_is_supported():
    reference = {
        "label_tier": "silver",
        "target_terms": ["useState"],
        "provenance": {
            "agreeing_families": ["openai", "microsoft"],
            "app_text_used_as_label": False,
            "t3_sent_text_used_as_label": False,
        },
    }
    assert coverage.reference_targets(reference, {"engine_family": "app-handy"}, "silver") == [
        "useState"
    ]
    reference["provenance"]["t3_sent_text_used_as_label"] = True
    assert coverage.reference_targets(reference, {"engine_family": "app-handy"}, "silver") is None


def test_prior_cutoff_may_be_recording_start_before_saved_completion():
    ctx = ContextBundle(terms=[Term("PriorThing")])
    item = {
        "recorded_at": "2026-10-14T12:01:00Z",
        "context_provenance": {
            "cutoff_at": "2026-10-14T12:00:00Z",
            "message_count": 1,
            "messages": [{"created_at": "2026-10-14T11:59:00Z"}],
        },
    }
    assert coverage.has_prior_context(item, ctx)
    item["context_provenance"]["messages"][0]["created_at"] = "2026-10-14T12:00:00Z"
    assert not coverage.has_prior_context(item, ctx)
    item["context_provenance"]["cutoff_at"] = "2026-10-14T12:02:00Z"
    assert not coverage.has_prior_context(item, ctx)


def test_no_context_never_falls_back_to_future_project():
    item = {"recorded_at": "2026-10-14T12:00:00Z", "context_provenance": {"message_count": 0}}
    assert not coverage.has_prior_context(item, ContextBundle(terms=[Term("FutureThing")]))


def test_language_strata_keep_dutch_and_mixed_separate():
    assert coverage.language_group({"language": "nl"}, "the unchecked baseline") == "nl"
    assert coverage.language_group({}, "ik wil dit niet") == "nl"
    assert coverage.language_group({}, "ik wil dit with the parser") == "mixed"
    assert coverage.language_group({}, "with the parser") == "en"
    assert coverage.language_group({}, "Parser") == "undetermined"


def test_failed_saved_outputs_keep_reference_denominator_and_gold_records(tmp_path):
    corpus = tmp_path / "corpus"
    (corpus / "contexts").mkdir(parents=True)
    (corpus / "contexts" / "fixture.json").write_text(
        json.dumps({"terms": [{"text": "useState"}]}), encoding="utf-8"
    )
    item = {
        "id": "fixture",
        "context_id": "fixture",
        "target_terms": ["useState"],
        "split": "test",
        "language": "en",
    }
    (corpus / "manifest.jsonl").write_text(json.dumps(item) + "\n", encoding="utf-8")
    saved = tmp_path / "saved.jsonl"
    records = [
        {"id": "fixture", "arm": "a", "engine_family": "fixture", "status": "failed", "text": ""},
        {
            "id": "fixture",
            "arm": "b",
            "engine_family": "fixture",
            "status": "ok",
            "text": "use state",
        },
    ]
    saved.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    output = tmp_path / "output"
    args = SimpleNamespace(
        corpus=corpus,
        references=None,
        subset_manifest=None,
        hypotheses=[saved],
        output=output,
        max_per_stratum=0,
        reference_kind="public-caption",
    )
    assert coverage.run(args) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert sum(row["targets"] for row in summary["strata"]) == 2
    emitted = coverage.read_jsonl(output / "records.jsonl")
    assert len(emitted) == 2
    assert emitted[0]["status"] == "failed"
    assert emitted[1]["text"] == "use state"
    assert summary["accepted_corrections_measured"] is False
