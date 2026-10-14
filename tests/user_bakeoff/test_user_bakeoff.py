import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from contextvoice.eval.user_bakeoff import (
    excluded_families, gold_references, language_stratum, make_engine, private_path,
    read_jsonl, run_arms, select_items, silver_gold_agreement, silver_reference,
    summarize, validate_arms,
)


def item(clip="one", **kwargs):
    return {"id": clip, "split": "dev", "date": "2026-09-01", "duration_s": 2,
            "audio": f"{clip}.wav", "original_text": "call use state", "context_terms": ["useState"], **kwargs}


def record(family, text="call useState", clip="one", **kwargs):
    return {"id": clip, "arm": family, "engine_family": family, "status": "ok", "text": text,
            "reference_vote": True, "hints": False, **kwargs}


def test_app_and_hinted_outputs_never_vote():
    rows = [record("app"), record("google", hints=True), record("openai")]
    ref = silver_reference(item(), rows)
    assert ref["label_tier"] == "pending_silver"
    assert ref["provenance"]["available_families"] == ["openai"]


def test_same_family_versions_are_one_vote_and_conflicts_abstain():
    rows = [record("google", arm="g1"), record("google", arm="g2"), record("openai")]
    ref = silver_reference(item(), rows)
    assert ref["provenance"]["agreement_families"] == 2
    rows[1]["text"] = "call other"
    ref = silver_reference(item(), rows)
    assert ref["label_tier"] == "pending_silver"
    assert ref["provenance"]["conflicting_families"] == ["google"]


def test_source_family_leaves_its_own_reference():
    rows = [record("google"), record("openai"), record("microsoft", "call something else")]
    assert silver_reference(item(), rows)["label_tier"] == "silver"
    summary, scored = summarize([item()], rows)
    assert {r["arm"] for r in scored} == {"microsoft"}
    assert summary["arms"]["google"]["all_references"]["scored_items"] == 0
    assert scored[0]["reference_provenance"]["agreeing_families"] == ["google", "openai"]


def test_majority_and_exact_normalized_agreement_are_required():
    rows = [record("a"), record("b"), record("c", "other"), record("d", "something")]
    assert silver_reference(item(), rows)["label_tier"] == "pending_silver"
    assert silver_reference(item(), rows[:3])["label_tier"] == "silver"
    assert silver_reference(item(), [record("a"), record("b", "call use state")])["label_tier"] == "pending_silver"


def test_case_punctuation_agreement_does_not_invent_term_spelling():
    rows = [record("a", "CALL useState!"), record("b", "call usestate")]
    ref = silver_reference(item(), rows)
    assert ref["label_tier"] == "silver"
    assert ref["target_terms"] == []
    rows.append(record("c", "call useState"))
    assert silver_reference(item(), rows)["target_terms"] == ["useState"]


def test_failures_and_missing_keep_gold_word_target_denominators():
    items = [item(), item("two")]
    gold = {i["id"]: {"text": "call useState", "label_tier": "gold", "target_terms": ["useState"], "provenance": {}} for i in items}
    rows = [record("a", status="failed", text="call useState")]
    summary, scored = summarize(items, rows, gold=gold)
    totals = summary["arms"]["a"]["all_references"]
    assert totals["target_count"] == 2 and totals["target_hits"] == 0
    assert totals["reference_words"] == 4 and totals["word_errors"] == 4
    assert totals["scored_failures"] == 2
    assert totals["genuine_wrong_changes"] is None


def test_derived_paths_exclude_base_family_dependencies():
    row = record("resolver", reference_exclude_families=["whisper", "google"], derived=True)
    assert excluded_families(row) == {"resolver", "whisper", "google"}
    rows = [record("whisper"), record("google"), record("microsoft"), row]
    summary, _ = summarize([item()], rows)
    assert summary["arms"]["resolver"]["all_references"]["scored_items"] == 0


def test_empty_failed_outputs_never_generate_silver():
    assert silver_reference(item(), [record("a", ""), record("b", status="failed")])["label_tier"] == "pending_silver"


def test_draft_and_acceptance_alone_are_not_transcript_gold():
    pack = {"schema_version": 1, "pack_id": "pack", "clips": [{"id": "one"}, {"id": "two"}]}
    reviews = {"schema_version": 1, "pack_id": "pack", "reviews": {
        "one": {"actual_said": "call useState", "completed": False, "decisions": {"a": "accept"}},
        "two": {"actual_said": "call useState", "completed": True}}}
    refs = gold_references(pack, reviews, [item(), item("two")])
    assert list(refs) == ["two"]
    assert refs["two"]["target_terms"] == ["useState"]
    reviews["pack_id"] = "wrong"
    with pytest.raises(ValueError):
        gold_references(pack, reviews, [item()])


def test_silver_gold_agreement_reports_error_and_language():
    items = [item(language="nl")]
    gold = {"one": {"text": "call different", "target_terms": []}}
    agreement = silver_gold_agreement(items, [record("a"), record("b")], gold)
    assert agreement["overall"]["compared_items"] == 1
    assert agreement["overall"]["wer"] == .5
    assert agreement["language_strata"]["nl"]["compared_items"] == 1


def test_language_strata_are_separate_heuristic_not_gold():
    assert language_stratum(item(original_text="ik wil graag dit veranderen")) == "nl"
    assert language_stratum(item(original_text="please change this for the project")) == "en"
    assert language_stratum(item(original_text="ik wil graag this for the project")) == "mixed"
    summary, _ = summarize([item(language="nl"), item("two", language="en")], [record("a")])
    assert summary["arms"]["a"]["language_strata"]["nl"]["eligible_items"] == 1
    assert summary["arms"]["a"]["language_strata"]["en"]["eligible_items"] == 1


def test_selection_preserves_date_holdout_and_controls_without_truth():
    pool = [item(str(i), control_candidate=i < 2) for i in range(5)]
    pool += [item(str(i), split="test", date="2026-10-01") for i in range(5, 10)]
    chosen = select_items(pool, dev_count=3, test_count=3)
    assert len(chosen) == 6
    assert any(i.get("control_candidate") for i in chosen)
    assert chosen == select_items(list(reversed(pool)), dev_count=3, test_count=3)
    pool[-1]["date"] = "2026-09-01"
    with pytest.raises(ValueError):
        select_items(pool)


def test_arm_validation_rejects_direct_cloud_english_force_and_untracked_spend():
    arm = {"name": "a", "transport": "openrouter", "family": "google", "hints": False}
    validate_arms([arm])
    for patch in ({"transport": "direct"}, {"family": "app"}, {"options": {"tag": "bad"}},
                  {"options": {"language": "en"}}, {"reference_vote": True, "hints": True}):
        with pytest.raises(ValueError):
            validate_arms([{**arm, **patch}])


def test_conflicting_outputs_raise_instead_of_picking_better_retry():
    with pytest.raises(ValueError):
        summarize([item()], [record("a"), record("a", "different")])


def test_private_writes_must_not_target_repo_or_installed_apps():
    with pytest.raises(ValueError):
        private_path(Path.cwd() / "private.json")


def test_run_saves_two_baselines_sanitizes_errors_and_resumes(tmp_path):
    sf.write(tmp_path / "one.wav", np.zeros(1600, dtype="float32"), 16000)
    rows = [item(post_processed_text="call useState")]
    arm = {"name": "a", "transport": "openrouter", "family": "a", "hints": False, "reference_vote": True}
    calls = []

    def factory(spec):
        def transcribe(audio, ctx):
            calls.append(1)
            raise RuntimeError("PRIVATE PROVIDER ECHO NEVER SAVE")
        return SimpleNamespace(transcribe=transcribe)

    stats = run_arms(rows, [arm], tmp_path, tmp_path / "out", allow_cloud=True, engine_factory=factory)
    assert stats == {"records": 3, "successes": 2, "failures_or_skips": 1}
    saved = (tmp_path / "out" / "records.jsonl").read_text()
    assert "PRIVATE PROVIDER" not in saved
    assert {r["arm"] for r in read_jsonl(tmp_path / "out" / "records.jsonl")} == {"a", "app-original", "app-post-processed"}
    run_arms(rows, [arm], tmp_path, tmp_path / "out", allow_cloud=True, engine_factory=factory)
    assert len(calls) == 1


def test_no_context_hint_arm_skips_cleanly_and_no_cloud_without_opt_in(tmp_path):
    arm = {"name": "a", "transport": "openrouter", "family": "a", "hints": True}
    with pytest.raises(ValueError):
        run_arms([item()], [arm], tmp_path, tmp_path / "out")
    run_arms([item()], [arm], tmp_path, tmp_path / "out", allow_cloud=True, engine_factory=lambda _: object())
    rows = read_jsonl(tmp_path / "out" / "records.jsonl")
    assert rows[-1]["error_kind"] == "NoPriorContext"


def test_factory_explicitly_sets_auto_language_for_whisper(monkeypatch):
    import contextvoice.asr.whisper as module
    seen = {}
    monkeypatch.setattr(module, "WhisperEngine", lambda **kwargs: seen.update(kwargs) or object())
    make_engine({"transport": "whisper"})
    assert seen["language"] is None
