import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from contextvoice.eval.user_bakeoff import (
    MEDOID_POLICY,
    excluded_families,
    gold_references,
    identifier_terms,
    language_stratum,
    make_engine,
    private_path,
    read_jsonl,
    run_arms,
    scheduled_cohort,
    select_items,
    silver_gold_agreement,
    silver_reference,
    summarize,
    validate_arms,
)


def item(clip="one", **kwargs):
    return {
        "id": clip,
        "split": "dev",
        "date": "2026-09-01",
        "duration_s": 2,
        "audio": f"{clip}.wav",
        "original_text": "call use state",
        "context_terms": ["useState"],
        **kwargs,
    }


def record(family, text="call useState", clip="one", **kwargs):
    return {
        "id": clip,
        "arm": family,
        "engine_family": family,
        "status": "ok",
        "text": text,
        "reference_vote": True,
        "hints": False,
        **kwargs,
    }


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
    assert (
        silver_reference(item(), [record("a"), record("b", "call use state")])["label_tier"]
        == "pending_silver"
    )


def test_case_punctuation_agreement_does_not_invent_term_spelling():
    rows = [record("a", "CALL useState!"), record("b", "call usestate")]
    ref = silver_reference(item(), rows)
    assert ref["label_tier"] == "silver"
    assert ref["target_terms"] == []
    rows.append(record("c", "call useState"))
    assert silver_reference(item(), rows)["target_terms"] == ["useState"]


def test_failures_and_missing_keep_gold_word_target_denominators():
    items = [item(), item("two")]
    gold = {
        i["id"]: {
            "text": "call useState",
            "label_tier": "gold",
            "target_terms": ["useState"],
            "provenance": {},
        }
        for i in items
    }
    rows = [record("a", status="failed", text="call useState")]
    summary, _scored = summarize(items, rows, gold=gold)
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
    assert (
        silver_reference(item(), [record("a", ""), record("b", status="failed")])["label_tier"]
        == "pending_silver"
    )


def test_draft_and_acceptance_alone_are_not_transcript_gold():
    pack = {"schema_version": 1, "pack_id": "pack", "clips": [{"id": "one"}, {"id": "two"}]}
    reviews = {
        "schema_version": 1,
        "pack_id": "pack",
        "reviews": {
            "one": {
                "actual_said": "call useState",
                "completed": False,
                "decisions": {"a": "accept"},
            },
            "two": {"actual_said": "call useState", "completed": True},
        },
    }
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
    assert agreement["overall"]["wer"] == 0.5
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
    for patch in (
        {"transport": "direct"},
        {"family": "app"},
        {"options": {"tag": "bad"}},
        {"options": {"language": "en"}},
        {"reference_vote": True, "hints": True},
    ):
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
    arm = {
        "name": "a",
        "transport": "openrouter",
        "family": "a",
        "hints": False,
        "reference_vote": True,
    }
    calls = []

    def factory(spec):
        def transcribe(audio, ctx):
            calls.append(1)
            raise RuntimeError("PRIVATE PROVIDER ECHO NEVER SAVE")

        return SimpleNamespace(transcribe=transcribe)

    stats = run_arms(
        rows, [arm], tmp_path, tmp_path / "out", allow_cloud=True, engine_factory=factory
    )
    assert stats == {"records": 3, "successes": 2, "failures_or_skips": 1}
    saved = (tmp_path / "out" / "records.jsonl").read_text()
    assert "PRIVATE PROVIDER" not in saved
    assert {r["arm"] for r in read_jsonl(tmp_path / "out" / "records.jsonl")} == {
        "a",
        "app-original",
        "app-post-processed",
    }
    run_arms(rows, [arm], tmp_path, tmp_path / "out", allow_cloud=True, engine_factory=factory)
    assert len(calls) == 1


def test_no_context_hint_arm_skips_cleanly_and_no_cloud_without_opt_in(tmp_path):
    arm = {"name": "a", "transport": "openrouter", "family": "a", "hints": True}
    with pytest.raises(ValueError):
        run_arms([item()], [arm], tmp_path, tmp_path / "out")
    run_arms(
        [item()],
        [arm],
        tmp_path,
        tmp_path / "out",
        allow_cloud=True,
        engine_factory=lambda _: object(),
    )
    rows = read_jsonl(tmp_path / "out" / "records.jsonl")
    assert rows[-1]["error_kind"] == "NoPriorContext"


def test_factory_explicitly_sets_auto_language_for_whisper(monkeypatch):
    import contextvoice.asr.whisper as module

    seen = {}
    monkeypatch.setattr(module, "WhisperEngine", lambda **kwargs: seen.update(kwargs) or object())
    make_engine({"transport": "whisper"})
    assert seen["language"] is None


def test_identifier_targets_do_not_need_or_manufacture_context():
    assert identifier_terms("Please use useState in AuthProvider.tsx with API and user_name.") == [
        "useState",
        "AuthProvider.tsx",
        "API",
        "user_name",
    ]
    ref = silver_reference(item(context_terms=[]), [record("a"), record("b")])
    assert ref["target_terms"] == ["useState"]


def test_high_support_medoid_is_independent_and_requires_three_families():
    base = "please rename useState in the current component and run the test suite"
    rows = [
        record("a", base),
        record("b", base.replace("current", "main")),
        record("c", base.replace("current", "new")),
        record("d", "entirely unrelated output"),
    ]
    assert silver_reference(item(), rows)["label_tier"] == "pending_silver"
    ref = silver_reference(item(), rows, policy=MEDOID_POLICY)
    assert ref["label_tier"] == "silver"
    assert ref["provenance"]["agreement_kind"] == "medoid_distance_le_0.12_support_ge_0.60"
    assert ref["provenance"]["agreement_families"] == 3
    assert (
        silver_reference(item(), rows, policy=MEDOID_POLICY, exclude_families=["a"])["label_tier"]
        == "pending_silver"
    )


def test_unscheduled_test_arms_are_not_failed_experiments():
    items = [item(), item("two", split="test")]
    arms = [{"name": "a"}, {"name": "b"}]
    schedule = scheduled_cohort(items, arms, {"arms": [{"name": "b"}]})
    assert schedule["a"] == {"one"}
    assert schedule["b"] == {"one", "two"}
    summary, _ = summarize(items, [record("a")], scheduled_ids=schedule)
    assert summary["arms"]["a"]["splits"]["test"]["eligible_items"] == 0
    assert summary["arms"]["a"]["all_references"]["failures_or_missing"] == 0


def test_gold_command_scores_before_ingestion_without_cloud_or_gpu(tmp_path, monkeypatch):
    from contextvoice import llm

    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("gold rescoring must be offline"))
    location = Path(__file__).parents[2] / "scripts" / "eval_user_bakeoff_gold.py"
    spec = importlib.util.spec_from_file_location("bakeoff_gold_command", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "contexts").mkdir()
    (tmp_path / "contexts" / "context.json").write_text(
        json.dumps({"terms": [], "snippets": [], "summary": ""})
    )
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(
        json.dumps(item(context_id="context", context_terms=[], language="en")) + "\n"
    )
    pack = {
        "schema_version": 1,
        "pack_id": "synthetic",
        "created_at": "2026-10-14T10:00:00Z",
        "clips": [
            {
                "id": "one",
                "original_text": "call use state",
                "variants": [{"id": "a", "text": "call useState"}],
                "metadata": {"memory_context": {"project": "synthetic"}},
            }
        ],
    }
    reviews = {
        "schema_version": 1,
        "pack_id": "synthetic",
        "revision": 1,
        "updated_at": "2026-10-14T11:00:00Z",
        "reviews": {"one": {"actual_said": "call useState", "completed": True, "decisions": {}}},
        "events": [],
    }
    for name, value in (("pack.json", pack), ("reviews.json", reviews)):
        (tmp_path / name).write_text(json.dumps(value))
    saved = tmp_path / "records.jsonl"
    saved.write_text(
        "\n".join(
            json.dumps(r)
            for r in [record("a"), record("b"), record("failed", text="", status="failed")]
        )
    )
    output = tmp_path / "gold"
    assert (
        module.main(
            [
                "--pack",
                str(tmp_path / "pack.json"),
                "--reviews",
                str(tmp_path / "reviews.json"),
                "--manifest",
                str(manifest),
                "--records",
                str(saved),
                "--output",
                str(output),
                "--frozen",
                str(tmp_path / "absent.json"),
                "--silver",
                str(tmp_path / "absent-silver.jsonl"),
                "--silver-by-arm",
                str(tmp_path / "absent-by-arm.jsonl"),
                "--memory-path",
                str(tmp_path / "memory.sqlite3"),
            ]
        )
        == 0
    )
    summary = json.loads((output / "summary.json").read_text())
    assert summary["completed_gold_items"] == 1
    assert summary["arms"]["failed"]["all_references"]["word_errors"] == 2
    assert summary["silver_to_gold_agreement"]["overall"]["normalized_exact_items"] == 1
    assert summary["memory_ingestion"]["status"] == "ingested"
    # Re-running the same user snapshot must not double-count learning.
    assert summary["memory_ingestion"]["report"]["gold_clips"] == 1


def test_gold_discovery_excludes_identifier_outputs_and_preserves_every_trial(tmp_path):
    location = Path(__file__).parents[2] / "scripts" / "eval_user_bakeoff_gold.py"
    spec = importlib.util.spec_from_file_location("bakeoff_gold_loader", location)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path = tmp_path / "records.jsonl"
    rows = [
        record("a", repeat=0),
        record("a", "call different", repeat=1),
        record("intent", "useState", output_kind="agent_identifiers"),
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    records = module.load_saved_outputs([path], {"one"})
    assert len(records) == 2
    assert {r["arm"] for r in records} == {"a#repeat=0", "a#repeat=1"}
    other = tmp_path / "other" / "records.jsonl"
    other.parent.mkdir()
    other.write_text(json.dumps(record("a", "another", repeat=0)))
    records = module.load_saved_outputs([path, other], {"one"})
    assert len(records) == 3


def test_saved_silver_gold_audit_does_not_rebuild_silver_with_gold_time_outputs():
    gold = {"one": {"text": "call changed", "target_terms": []}}
    saved = {"one": {"label_tier": "silver", "text": "call useState"}}
    stats = silver_gold_agreement([item()], [], gold, saved_references=saved)
    assert stats["overall"]["wer"] == 0.5


def test_english_default_assemblyai_preserves_outputs_but_dutch_is_not_term_miss():
    clip = item(language="nl")
    assembly = record("assemblyai", "translated into English")
    assert silver_reference(clip, [assembly, record("other")])["label_tier"] == "pending_silver"
    summary, _ = summarize([clip], [assembly, record("a"), record("b")])
    metrics = summary["arms"]["assemblyai"]["all_references"]
    assert metrics["successes"] == 1
    assert metrics["scored_items"] == 0
    assert metrics["language_capability_excluded_items"] == 1
    assert metrics["term_acc"] is None


def test_context_ablations_use_only_genuine_context_not_missing_asr_failures():
    items = [item(has_prior_context=True), item("two", has_prior_context=False)]
    schedule = scheduled_cohort(
        items, [{"name": "raw", "hints": False}, {"name": "hinted", "hints": True}]
    )
    assert schedule["hinted"] == {"one"}
    assert schedule["raw"] == {"one", "two"}
    summary, _ = summarize(items, [record("hinted")], scheduled_ids=schedule)
    assert summary["arms"]["hinted"]["context_strata"]["no_prior_context"]["eligible_items"] == 0


def test_gold_intent_overlay_excludes_intent_and_correction_families(tmp_path, monkeypatch):
    scripts = Path(__file__).parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "bakeoff_intent_overlay", scripts / "eval_user_bakeoff_gold.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cohort = tmp_path / "intent-cohort"
    (cohort / "dev").mkdir(parents=True)
    prepared = {
        **item(language="en"),
        "term_inventory": ["useState"],
        "reference_exclude_families": ["openai"],
        "reference": {"label_tier": "pending_silver"},
        "language_group": "en",
    }
    (cohort / "prepared.jsonl").write_text(json.dumps(prepared))
    records = [
        {
            "id": "one",
            "model": "openai/gpt-6.1-sol",
            "mode": mode,
            "output_kind": "agent_identifiers",
            "identifiers": ["useState"],
            "status": "ok",
            "reference_exclude_families": ["openai"],
        }
        for mode in ("raw", "corrected", "agent")
    ]
    path = cohort / "dev" / "records.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records))
    reviews = {"reviews": {"one": {"completed": True, "actual_said": "call useState"}}}
    result = module.rescore_saved_intent(
        [path],
        reviews,
        {"one"},
        tmp_path / "gold",
        items=[item(language="en")],
        source_records=[record("openai", "wrong"), record("google"), record("microsoft")],
        policy="independent-family-normalized-exact-v1",
    )
    assert result["status"] == "rescored"
    summary = Path(result["groups"][0]["summary"])
    overlay = read_jsonl(summary.parent / "silver-overlay.jsonl")
    assert overlay[0]["provenance"]["available_families"] == ["google", "microsoft"]
    assert json.loads(summary.read_text())["silver_to_gold"]["independent_silver_n"] == 1


def test_paid_failures_open_circuit_without_retry_or_denominator_loss(tmp_path):
    sf.write(tmp_path / "one.wav", np.zeros(1600, dtype="float32"), 16000)
    items = [item(str(i), audio="one.wav") for i in range(7)]
    arm = {"name": "bounded", "transport": "openrouter", "family": "google", "hints": False}
    calls = []

    def factory(_):
        def transcribe(*_args):
            calls.append(1)
            raise RuntimeError("private echo")

        return SimpleNamespace(transcribe=transcribe)

    run_arms(items, [arm], tmp_path, tmp_path / "out", allow_cloud=True, engine_factory=factory)
    records = [r for r in read_jsonl(tmp_path / "out" / "records.jsonl") if r["arm"] == "bounded"]
    assert len(calls) == 3
    assert len(records) == 7
    assert sum(r.get("error_kind") == "ConsecutiveFailureCircuit" for r in records) == 4
    run_arms(items, [arm], tmp_path, tmp_path / "out", allow_cloud=True, engine_factory=factory)
    assert len(calls) == 3
