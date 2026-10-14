"""Synthetic cross-worker saved-record contracts; private stores remain on D:."""
import importlib
import json
from pathlib import Path

import pytest

from contextvoice.resolve.proposal_gate import GateConfig


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("proposal_gate_replay"), importlib.import_module("proposal_gate_corpus")


def item(identifier="one", context=True, language="en"):
    return {"id": identifier, "split": "dev", "context_id": identifier, "language_hint": language,
            "context_provenance": {"message_count": 1 if context else 0,
                "sent_text_as_reference": False, "cutoff_at": "2026-10-01T10:00:00+00:00",
                "messages": [{"created_at": "2026-10-01T09:00:00+00:00"}] if context else []}}


def record(identifier, arm, family, text, **kwargs):
    return {"id": identifier, "arm": arm, "engine_family": family,
            "text": text, "status": "ok", **kwargs}


def test_context_only_and_source_family_exclusions(modules):
    _, corpus = modules
    records = [record("one", "whisper", "local", "rename you state"),
               record("one", "sol", "openai", "rename useState", reference_exclude_families=["upstream"]),
               record("two", "whisper", "local", "rename you state"),
               record("two", "sol", "openai", "rename useState")]
    saved, summary = corpus.replay([item(), item("two", False)], records,
                                   lambda item: {"terms": [{"text": "useState", "spoken_forms": ["use state"]}]},
                                   raw_arm="whisper", proposal_arms=["sol"])
    assert len(saved) == 1
    assert saved[0]["text"] == "rename useState"
    assert saved[0]["reference_exclude_families"] == ["local", "openai", "upstream"]
    assert saved[0]["reference_vote"] is False
    assert summary["excluded_no_prior_context"] == 1


def test_failures_remain_in_denominator_and_raw_post_are_distinct(modules):
    _, corpus = modules
    records = [record("one", "app-original", "app", "heard raw"),
               record("one", "app-postprocessed", "app", "heard post"),
               record("one", "sol", "openai", "", status="failed")]
    for raw_arm, expected in [("app-original", "heard raw"), ("app-postprocessed", "heard post")]:
        saved, summary = corpus.replay([item()], records, lambda item: {},
                                       raw_arm=raw_arm, proposal_arms=["sol"])
        assert saved[0]["status"] == "failed"
        assert saved[0]["text"] == expected
        assert saved[0]["fallback"]
        assert summary["status_counts"]["failures"] == 1


def test_language_strata_and_mixed_abstention(modules):
    _, corpus = modules
    records = [record("one", "app-original", "app", "ik wil the cloud"),
               record("one", "sol", "openai", "ik wil the Claude")]
    saved, summary = corpus.replay([item(language="mixed")], records, lambda item: {}, proposal_arms=["sol"])
    assert saved[0]["language_stratum"] == "mixed"
    assert saved[0]["text"] == "ik wil the cloud"
    assert summary["strata"][0]["language"] == "mixed"
    assert saved[0]["gate"]["decisions"][0]["reason"] == "language_abstain"


def test_no_context_means_zero_contextual_measurement(modules):
    _, corpus = modules
    def loader(item):
        raise AssertionError("no future context lookup")
    saved, summary = corpus.replay([item(context=False)], [], loader, proposal_arms=["sol"])
    assert saved == []
    assert summary["context_bearing_items"] == 0


def test_future_or_unlabelled_reference_context_rejected(modules):
    _, corpus = modules
    value = item()
    value["context_provenance"]["messages"][0]["created_at"] = "2026-10-01T10:00:00+00:00"
    with pytest.raises(ValueError, match="future"):
        corpus.contextual(value)
    value = item()
    value["context_provenance"]["sent_text_as_reference"] = True
    with pytest.raises(ValueError, match="sent-message"):
        corpus.contextual(value)


def test_prepared_records_private_storage_and_no_reference_votes(modules, tmp_path):
    replay, _ = modules
    path = tmp_path / "prepared.jsonl"
    path.write_text(json.dumps({"id": "synthetic", "arm": "sol", "raw_text": "use state",
                               "text": "useState", "context_scope": "strictly_prior",
                               "engine_family": "openai", "raw_engine_families": ["local"]}) + "\n")
    output = tmp_path / "out"
    summary = replay.saved_records(path, output, GateConfig())
    saved = replay.rows(output / "records.jsonl")
    assert saved[0]["reference_vote"] is False
    assert saved[0]["reference_exclude_families"] == ["local", "openai"]
    assert summary["changed_items"] == 1
    with pytest.raises(ValueError):
        replay.storage(Path(__file__).resolve().parent / "private.json")


def test_public_dev_expected_and_frozen_hash(modules, tmp_path):
    replay, _ = modules
    summary = replay.public_dev(tmp_path, GateConfig())
    assert summary["exact_expected"] == summary["items"] == 20
    assert len(summary["fixture_sha256"]) == 64
