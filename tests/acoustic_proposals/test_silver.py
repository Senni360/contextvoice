import importlib.util
from pathlib import Path


def module():
    path = Path(__file__).resolve().parents[2] / "scripts/acoustic_proposal_silver.py"
    spec = importlib.util.spec_from_file_location("acoustic_proposal_silver", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_silver_excludes_scored_family_and_dependencies_before_reference():
    calls = []

    def reference(item, sources, **kwargs):
        calls.append(kwargs)
        return {"label_tier": "silver", "text": "rename useState now", "target_terms": ["useState"]}

    candidate = {
        "id": "public",
        "arm": "gate-acoustic",
        "engine_family": "elevenlabs",
        "reference_exclude_families": ["app", "whisper"],
        "split": "dev",
        "language": "en",
        "text": "rename useState now",
        "status": "ok",
    }
    summary, _private = module().score_saved(
        [{"id": "public"}], [candidate], [], reference, policy="test"
    )
    assert calls[0]["exclude_families"] == ["app", "elevenlabs", "whisper"]
    assert summary["strata"][0]["target_hits"] == 1
    assert summary["strata"][0]["genuine_wrong_changes"] is None


def test_skipped_dutch_language_not_scored_as_english_term_miss():
    def reference(*args, **kwargs):
        raise AssertionError("unsupported language must not enter accuracy denominator")

    row = {
        "id": "public",
        "arm": "gate-acoustic",
        "split": "dev",
        "language": "nl",
        "status": "skipped",
        "text": "public synthetic",
    }
    summary, private = module().score_saved([{"id": "public"}], [row], [], reference, policy="test")
    assert not private and summary["strata"][0]["silver_term_accuracy"] is None
    assert summary["strata"][0]["excluded_unsupported_language"] == 1


def test_failed_output_keeps_silver_denominator():
    def reference(*args, **kwargs):
        return {"label_tier": "silver", "text": "rename useState now", "target_terms": ["useState"]}

    row = {
        "id": "public",
        "arm": "gate-acoustic",
        "split": "dev",
        "language": "en",
        "status": "failed",
        "text": "rename useState now",
        "engine_family": "source",
    }
    summary, _ = module().score_saved([{"id": "public"}], [row], [], reference, policy="test")
    result = summary["strata"][0]
    assert result["target_count"] == 1 and result["target_hits"] == 0
    assert result["word_errors"] == 3 and result["status_failed"] == 1
