"""Independent synthetic regressions of sprint worker APIs, offline and CPU only.

After integration these import merged modules normally. Before integration,
CONTEXTVOICE_REVIEW_WORKTREES optionally points to sibling worker checkouts for
read-only source loading; PYTHONPATH stays on the reviewer's own src directory.
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from contextvoice import llm

OWNERS = {
    "contextvoice.eval.user_bakeoff": "s3-u-eval",
    "contextvoice.resolve.proposal_gate": "s3-s-gate",
    "contextvoice.context.personal_memory": "s3-x-memory",
    "contextvoice.data.correction_memory": "s3-x-memory",
    "contextvoice.asr.openrouter_transcribe": "s3-u-direct",
}


def module(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
    root = os.environ.get("CONTEXTVOICE_REVIEW_WORKTREES")
    if not root:
        pytest.skip("sprint worker API not integrated; optional read-only source root not supplied")
    source = Path(root) / OWNERS[name] / "src" / Path(*name.split(".")).with_suffix(".py")
    if not source.is_file():
        pytest.skip("worker API not yet published")
    spec = importlib.util.spec_from_file_location(name, source)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture(autouse=True)
def offline_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("independent review must not call providers")
    monkeypatch.setattr(llm, "chat", forbidden)
    monkeypatch.setattr(httpx, "post", forbidden)
    monkeypatch.setattr(httpx, "get", forbidden)
    monkeypatch.setattr(httpx.Client, "request", forbidden)


def vote(family, text="rename useState", *, arm=None, **changes):
    row = {"id": "fixture", "arm": arm or family, "engine_family": family,
           "text": text, "status": "ok", "hints": False, "reference_vote": True}
    row.update(changes)
    return row


def test_engine_settings_do_not_supply_two_independent_silver_votes():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    ref = bakeoff.silver_reference({"id": "fixture"}, [
        vote("one-family", arm="one-model-fast"), vote("one-family", arm="one-model-slow"),
    ])
    assert ref["label_tier"] == "pending_silver"


def test_context_hint_and_app_outputs_cannot_vote_for_silver():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    ref = bakeoff.silver_reference({"id": "fixture"}, [
        vote("a"), vote("b", hints=True), vote("app"), vote("c", derived=True),
    ])
    assert ref["label_tier"] == "pending_silver"


def test_family_conflicting_outputs_abstain_instead_of_best_retry_selection():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    ref = bakeoff.silver_reference({"id": "fixture"}, [
        vote("a", arm="a-first"), vote("a", "other answer", arm="a-second"), vote("b"),
    ])
    assert ref["label_tier"] == "pending_silver"
    assert "a" in ref["provenance"]["conflicting_families"]


def test_leave_source_family_out_requires_two_other_families():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    rows = [vote("a"), vote("b")]
    ref = bakeoff.silver_reference({"id": "fixture"}, rows, exclude_families={"a"})
    assert ref["label_tier"] == "pending_silver"
    rows.append(vote("c"))
    ref = bakeoff.silver_reference({"id": "fixture"}, rows, exclude_families={"a"})
    assert ref["label_tier"] == "silver"
    assert set(ref["provenance"]["agreeing_families"]) == {"b", "c"}


def test_silver_term_spelling_needs_independent_exact_case_votes():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    ref = bakeoff.silver_reference({"id": "fixture", "context_terms": ["useState"]}, [
        vote("a"), vote("b", "rename usestate"),
    ])
    assert ref["label_tier"] == "silver"
    assert ref["target_terms"] == []


def test_failed_output_keeps_reference_words_and_target_denominator():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    item = {"id": "fixture", "split": "test", "language": "en",
            "context_terms": ["useState"], "original_text": "rename you state"}
    rows = [vote("a"), vote("b"), vote("c", "", status="failed")]
    summary, _ = bakeoff.summarize([item], rows)
    failed = summary["arms"]["c"]["all_references"]
    assert failed["target_count"] == 1 and failed["target_hits"] == 0
    assert failed["reference_words"] == 2 and failed["word_errors"] == 2
    assert failed["scored_failures"] == 1
    assert summary["genuine_wrong_changes"] is None


def test_derived_path_excludes_upstream_asr_family():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    item = {"id": "fixture", "split": "test", "language": "en", "context_terms": ["useState"]}
    rows = [vote("a"), vote("b"), vote("c"), vote("resolver", arm="derived-path",
            derived=True, reference_exclude_families=["a"])]
    _, scored = bakeoff.summarize([item], rows)
    row = next(row for row in scored if row["arm"] == "derived-path")
    assert set(row["reference_provenance"]["agreeing_families"]) == {"b", "c"}


def test_pack_drafts_and_accept_buttons_are_not_transcript_gold():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    pack = {"schema_version": 1, "pack_id": "fixture", "clips": [{"id": "fixture"}]}
    reviews = {"schema_version": 1, "pack_id": "fixture", "reviews": {
        "fixture": {"completed": False, "actual_said": "rename useState",
                    "decisions": {"variant": "accept"}},
    }}
    assert bakeoff.gold_references(pack, reviews, []) == {}
    reviews["reviews"]["fixture"].update(completed=True, actual_said=" ")
    assert bakeoff.gold_references(pack, reviews, []) == {}


@pytest.mark.parametrize("source", ["t3_sent", "sent_diff", "silver", "app_transcript"])
def test_actual_memory_api_refuses_unchecked_sources(tmp_path, source):
    memory_api = module("contextvoice.context.personal_memory")
    memory = memory_api.PersonalMemory(tmp_path / "fixture.sqlite3")
    action = memory_api.ReviewAction("fixture", source, "accept", "you state", "useState",
                                     "2026-10-14T16:00:00Z")
    with pytest.raises(ValueError, match="only explicit review"):
        memory.ingest([action])
    assert memory.lookup("you state") == []


def test_actual_memory_uses_strict_earlier_review_cutoff_and_reject_suppression(tmp_path):
    memory_api = module("contextvoice.context.personal_memory")
    memory = memory_api.PersonalMemory(tmp_path / "fixture.sqlite3")
    at = "2026-10-14T16:00:00Z"
    memory.ingest([memory_api.ReviewAction("accept", "review_panel", "accept",
                                         "you state", "useState", at)])
    assert memory.lookup("you state", before=at) == []
    assert memory.lookup("you state", before="2026-10-14T16:00:01Z")
    memory.ingest([memory_api.ReviewAction("reject", "review_panel", "reject",
                                         "you state", "useState", "2026-10-14T16:00:02Z")])
    assert memory.lookup("you state") == []


def test_completed_pack_answer_revoked_to_draft_removes_memory(tmp_path):
    memory_api = module("contextvoice.context.personal_memory")
    ingestion = module("contextvoice.data.correction_memory")
    memory = memory_api.PersonalMemory(tmp_path / "fixture.sqlite3")
    pack = {"schema_version": 1, "pack_id": "fixture", "created_at": "2026-10-14T16:00:00Z",
            "clips": [{"id": "fixture", "original_text": "rename you state", "variants": []}]}
    reviews = {"schema_version": 1, "pack_id": "fixture", "revision": 1,
               "updated_at": "2026-10-14T16:00:01Z", "events": [], "reviews": {
                   "fixture": {"completed": True, "actual_said": "rename useState", "decisions": {}},
               }}
    ingestion.ingest_review_pack(memory, pack, reviews)
    assert memory.lookup("you state")
    reviews.update(revision=2, updated_at="2026-10-14T16:00:02Z")
    reviews["reviews"]["fixture"]["completed"] = False
    ingestion.ingest_review_pack(memory, pack, reviews)
    assert memory.lookup("you state") == []


def test_gate_callback_error_is_sanitized_and_fails_closed(monkeypatch):
    gate_api = module("contextvoice.resolve.proposal_gate")
    monkeypatch.setattr(gate_api, "_distance", lambda *args: 0.01)
    marker = "SYNTHETIC_PRIVATE_PROVIDER_ERROR"
    def broken(span):
        raise RuntimeError(marker)
    result = gate_api.gate("rename cloud", "rename Claude", acoustic=broken)
    assert result.text == "rename cloud"
    assert marker not in repr(result)
    assert marker not in str(result.to_dict())
    assert result.rejected[0].acoustic_status == "error"


def test_gate_structural_edits_abstain_even_with_positive_acoustic(monkeypatch):
    gate_api = module("contextvoice.resolve.proposal_gate")
    monkeypatch.setattr(gate_api, "_distance", lambda *args: 0)
    result = gate_api.gate("set value 1.2", "set value 12", acoustic=lambda span: {
        "accepted": True, "measured": True,
    })
    assert result.text == "set value 1.2"


def test_transport_autodetect_omits_english_hint_and_includes_encoding(monkeypatch):
    transport = module("contextvoice.asr.openrouter_transcribe")
    captured = {}
    def stub(messages, model, *, endpoint, transcription_options, **kwargs):
        captured.update(transcription_options)
        return SimpleNamespace(text="synthetic public fixture", usage={}, finish_reason="stop",
                               cost_usd=0, request_latency_ms=1, provider=None, service_tier=None)
    monkeypatch.setattr(llm, "chat", stub)
    engine = transport.OpenRouterTranscribeEngine(model="microsoft/mai-1", allow_cloud=True,
                                                  language=None, endpoint="audio/transcriptions")
    result = engine.transcribe(np.zeros(1600, dtype=np.float32))
    assert "language" not in captured
    assert result.metadata["language_hint"] is None
    assert result.metadata["client_wall_ms"] >= result.metadata["encoding_ms"]
    assert result.metadata["mode"] == "batch" and not result.metadata["streaming_supported"]
