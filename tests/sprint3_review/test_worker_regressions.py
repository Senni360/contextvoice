"""Independent synthetic regressions of sprint worker APIs, offline and CPU only.

After integration these import merged modules normally. Before integration,
CONTEXTVOICE_REVIEW_WORKTREES optionally points to sibling worker checkouts for
read-only source loading; PYTHONPATH stays on the reviewer's own src directory.
"""

import importlib
import importlib.util
import json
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


def gold_script():
    module("contextvoice.eval.user_bakeoff")
    source = Path(__file__).resolve().parents[2] / "scripts" / "eval_user_bakeoff_gold.py"
    if not source.is_file():
        root = os.environ.get("CONTEXTVOICE_REVIEW_WORKTREES")
        if not root:
            pytest.skip("gold workflow not integrated")
        source = Path(root) / "s3-u-eval" / "scripts" / "eval_user_bakeoff_gold.py"
    if not source.is_file():
        pytest.skip("gold workflow not yet published")
    spec = importlib.util.spec_from_file_location("sprint3_review_gold_workflow", source)
    loaded = importlib.util.module_from_spec(spec)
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


def test_actual_bakeoff_factory_propagates_consent_and_autodetection():
    module("contextvoice.asr.openrouter_transcribe")
    bakeoff = module("contextvoice.eval.user_bakeoff")
    engine = bakeoff.make_engine({"transport": "openrouter", "model": "microsoft/mai-1",
                                  "hints": False, "options": {}})
    assert engine.allow_cloud is True
    assert engine.language is None
    assert engine.tag == "s3-u-eval"


def test_actual_multilingual_bakeoff_rejects_forced_english_policy():
    bakeoff = module("contextvoice.eval.user_bakeoff")
    arm = {"name": "fixture", "transport": "openrouter", "family": "fixture",
           "reference_vote": True, "hints": False, "options": {"language": "en"}}
    with pytest.raises(ValueError, match="autodetection"):
        bakeoff.validate_arms([arm])


def test_gold_discovery_keeps_agent_intent_out_of_transcript_wer(tmp_path):
    script = gold_script()
    records = tmp_path / "mixed-output-kinds.jsonl"
    transcript = vote("a")
    intent = vote("coding-model", "useState", arm="agent-mode", output_kind="agent_identifiers",
                  identifiers=["useState"])
    records.write_text(json.dumps(transcript) + "\n" + json.dumps(intent) + "\n", encoding="utf-8")
    loaded = script.load_saved_outputs([records], {"fixture"})
    assert [r["arm"] for r in loaded] == ["a"]


def test_one_command_gold_rescore_all_saved_paths_and_memory_use_synthetic_gold(tmp_path):
    script = gold_script()
    at = "2026-10-14T16:00:00Z"
    manifest = tmp_path / "manifest.jsonl"
    item = {"id": "fixture", "split": "test", "language": "en", "context_id": "fixture",
            "original_text": "rename you state", "transcription_text": "rename you state"}
    manifest.write_text(json.dumps(item) + "\n", encoding="utf-8")
    contexts = tmp_path / "contexts"
    contexts.mkdir()
    (contexts / "fixture.json").write_text(json.dumps({
        "summary": "", "snippets": [], "terms": [{"text": "useState"}],
    }), encoding="utf-8")
    pack = {"schema_version": 1, "pack_id": "synthetic-fixture", "created_at": at,
            "clips": [{"id": "fixture", "original_text": "rename you state", "variants": []}]}
    reviews = {"schema_version": 1, "pack_id": "synthetic-fixture", "revision": 1,
               "updated_at": at, "events": [], "reviews": {"fixture": {
                   "completed": True, "actual_said": "rename useState", "decisions": {},
               }}}
    pack_file, reviews_file, records_file = (tmp_path / n for n in ("pack.json", "reviews.json", "records.jsonl"))
    pack_file.write_text(json.dumps(pack), encoding="utf-8")
    reviews_file.write_text(json.dumps(reviews), encoding="utf-8")
    records_file.write_text("".join(json.dumps(r) + "\n" for r in [
        vote("a"), vote("b"), vote("c", "", status="failed"),
    ]), encoding="utf-8")
    output, memory_path = tmp_path / "gold-output", tmp_path / "gold-memory.sqlite3"
    assert script.main([
        "--manifest", str(manifest), "--pack", str(pack_file), "--reviews", str(reviews_file),
        "--records", str(records_file), "--output", str(output), "--memory-path", str(memory_path),
        "--frozen", str(tmp_path / "absent-freeze.json"),
    ]) == 0
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["completed_gold_items"] == 1
    assert {"a", "b", "c"} <= set(summary["arms"])
    failed = summary["arms"]["c"]["all_references"]
    assert failed["target_count"] == 1 and failed["target_hits"] == 0
    assert failed["word_errors"] == failed["reference_words"] == 2
    assert summary["silver_to_gold_agreement"] is not None
    assert summary["memory_ingestion"]["status"] == "ingested"
    memory_api = module("contextvoice.context.personal_memory")
    assert memory_api.PersonalMemory(memory_path).lookup("you state")
