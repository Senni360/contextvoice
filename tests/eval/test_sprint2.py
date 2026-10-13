"""Offline contracts that protect paired comparisons and downstream heard-text reuse."""

import importlib.util
import json
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from contextvoice.eval.manifest import Utterance
from contextvoice.eval.sprint2 import (
    ResolverDeadline,
    audio_hash,
    choice_resolver,
    context_views,
    evaluate_pair,
    failure,
    hypothesis_row,
    index_hypotheses,
    infer_hypotheses,
    restored_transcript,
    summarize,
)
from contextvoice.types import (
    Candidate,
    ContextBundle,
    RichTranscript,
    Span,
    Term,
    Transcript,
    WordHyp,
)


@pytest.fixture
def utterance(tmp_path):
    (tmp_path / "clip.wav").write_bytes(b"audio-test-not-acoustic")
    return Utterance("clip", "clip.wav", "rename AuthProvider", "project", ("AuthProvider",),
                     tmp_path, source="fixture", speaker="speaker", split="dev")


def saved(utterance, text="rename auth provider"):
    row = hypothesis_row("fixture", utterance, "whisper")
    row.update(status="ok", heard_text=text, audio_sha256=audio_hash(utterance.audio_path),
               timings_ms={"asr":20, "audio_load":2})
    return row


def test_paired_context_and_decision_use_same_heard_text_and_fa_inventory(utterance):
    views = {"production": ContextBundle([Term("AuthProvider", ["auth provider"], kind="identifier"), Term("Claude")]),
             "live": ContextBundle([Term("AuthProvider", ["auth provider"], kind="identifier")])}
    calls = []

    def decide(rich, context):
        calls.append(rich.base.text)
        return rich.plain() + " Claude"

    rows = list(evaluate_pair("fixture", utterance, "whisper", saved(utterance), views,
                              decision=decide))
    assert len(rows) == 5
    assert {row["heard_text"] for row in rows} == {"rename auth provider"}
    assert calls == ["rename auth provider"] * 2
    assert [r["metrics"]["target_hits"] for r in rows] == [0, 1, 1, 1, 1]
    # Claude is absent from live context, but the common FA inventory still counts it.
    assert [r["metrics"]["term_fa"] for r in rows] == [0, 0, 1, 0, 1]
    assert rows[-1]["active_context_terms"] == ["AuthProvider"]
    group = next(group for group in summarize(rows)["groups"]
                 if group["context"] == "live" and group["decision"] == "on")
    assert group["paired_vs_raw"]["target_gains"] == 1
    assert group["paired_vs_raw"]["new_false_terms"] == 1


def test_failures_remain_in_full_micro_denominators(utterance):
    ok = next(evaluate_pair("fixture", utterance, "whisper", saved(utterance, "rename AuthProvider"),
                            {}))
    other = Utterance("other", "clip.wav", "AuthProvider now one two three", None,
                      ("AuthProvider",), utterance.root, split="dev")
    failed = next(evaluate_pair("fixture", other, "whisper", None, {}))
    group = summarize([ok, failed])["groups"][0]
    assert (group["attempted"], group["successful"], group["failed"]) == (2, 1, 1)
    full = group["full_denominator"]
    assert (full["target_hits"], full["target_count"], full["term_acc"]) == (1, 2, .5)
    assert (full["word_errors"], full["reference_words"], full["wer_micro"]) == (5, 7, 5/7)
    assert full["term_fa_unknown_rows"] == 1
    assert group["successful_only"]["wer_micro"] == 0
    assert group["latency_ms"]["fresh_composed"]["count"] == 1


def test_missing_context_is_error_and_fa_not_silently_zero(utterance):
    views, errors = context_views(utterance, {"production": None, "live": None})
    assert not views and set(errors) == {"production", "live"}
    rows = list(evaluate_pair("fixture", utterance, "whisper", saved(utterance), views, errors))
    assert [r["status"] for r in rows] == ["ok", "error", "error"]
    assert all(r["metrics"]["term_fa"] is None for r in rows)


def test_ranker_receives_independent_query_not_reference(utterance):
    directory = utterance.root / "contexts"
    directory.mkdir()
    (directory / "project.json").write_text(json.dumps({
        "summary": "previous chat about frontend", "snippets": ["working in hooks"],
        "terms": [{"text": "AuthProvider"}]}), encoding="utf-8")
    calls = []

    def ranker(context, query, top_k):
        calls.append((query, top_k))
        return context

    views, errors = context_views(utterance, {"production": None}, ranker=ranker)
    assert not errors and "ranked" in views
    assert calls == [("previous chat about frontend\nworking in hooks", 64)]
    assert utterance.text not in calls[0][0]


def test_ranker_without_independent_query_fails(utterance):
    views, errors = context_views(
        Utterance("clip", "clip.wav", "rename AuthProvider", None, ("AuthProvider",), utterance.root),
        {"production": None}, ranker=lambda *args, **kwargs: ContextBundle())
    assert "ranked" in errors and "ranked" not in views


def test_replay_keeps_asr_timing_separate_and_rejects_changed_audio(utterance):
    hypothesis = saved(utterance)
    rows = list(evaluate_pair("fixture", utterance, "whisper", hypothesis, {}, replay=True))
    group = summarize(rows)["groups"][0]
    assert group["latency_ms"]["fresh_composed"]["count"] == 0
    assert group["saved_asr_ms"]["p50"] == 20
    utterance.audio_path.write_bytes(b"changed")
    changed = list(evaluate_pair("fixture", utterance, "whisper", hypothesis, {}, replay=True))
    assert changed[0]["status"] == "error"
    assert changed[0]["metrics"]["target_count"] == 1


def test_portable_hypotheses_support_cloud_text_and_reject_duplicates(utterance):
    row = saved(utterance)
    row["backend"] = "cloud-example"
    assert restored_transcript(row).text == row["heard_text"]
    assert index_hypotheses([row])[("fixture", "clip", "cloud-example")] == row
    with pytest.raises(ValueError, match="duplicate"):
        index_hypotheses([row, row])
    row["heard_text"] = None
    with pytest.raises(ValueError, match="heard_text"):
        index_hypotheses([row])


def test_inference_loads_audio_outside_session_and_publishes_after_release(utterance):
    class Engine:
        active = False
        sessions = 0

        @contextmanager
        def session(self):
            self.active = True
            self.sessions += 1
            try:
                yield self
            finally:
                self.active = False

        def transcribe(self, audio, context):
            assert self.active and context is None
            return Transcript("rename auth provider", words=[WordHyp("rename", 0, 1, .9)])

    engine = Engine()

    def loader(path):
        assert not engine.active
        return "audio", 2

    def publish(row):
        assert not engine.active

    utterances = [replace(utterance, id=f"clip-{i}") for i in range(3)]
    rows = list(infer_hypotheses("fixture", utterances, "whisper", engine,
                                audio_loader=loader, on_row=publish, session_seconds=1e-12))
    assert rows[0]["status"] == "ok"
    assert rows[0]["reference"] == utterance.text
    assert rows[0]["speaker"] == "speaker"
    assert restored_transcript(rows[0]).words[0].prob == .9
    assert len(rows) == 3 and engine.sessions == 3


def test_hinted_inference_uses_only_prebuilt_context_and_freezes_transport(utterance):
    context = ContextBundle([Term("AuthProvider")])

    class Engine:
        def __init__(self):
            self.hint_diagnostics = {"effective_terms": ["AuthProvider"]}

        @contextmanager
        def session(self):
            yield self

        def transcribe(self, audio, ctx):
            assert ctx is context
            return Transcript("AuthProvider")

    engine = Engine()
    row = next(infer_hypotheses("fixture", [utterance], "whisper-hinted", engine,
                               audio_loader=lambda _: ("audio", 2),
                               asr_contexts={utterance.id: context}))
    assert row["status"] == "ok" and row["asr_context"] == "provided"
    assert row["asr_context_bundle"]["terms"][0]["text"] == "AuthProvider"
    engine.hint_diagnostics["effective_terms"].clear()
    assert row["hint_diagnostics"]["effective_terms"] == ["AuthProvider"]


def test_model_load_failure_is_saved_for_each_selected_utterance(utterance):
    class Engine:
        @contextmanager
        def session(self):
            raise RuntimeError("sensitive upstream message")
            yield

    rows = list(infer_hypotheses("fixture", [utterance], "whisper", Engine(),
                                audio_loader=lambda _: ("audio", 2)))
    assert rows[0]["status"] == "error"
    assert rows[0]["error"] == {"type": "RuntimeError"}
    assert rows[0]["heard_text"] is None


def test_failure_only_categorizes_known_provider_errors():
    assert failure(RuntimeError("LLM provider did not complete output; partial output discarded")) == {
        "type": "RuntimeError", "reason": "provider_output_incomplete"}
    assert failure(RuntimeError("private upstream details")) == {"type": "RuntimeError"}


def test_no_audio_no_model_session(utterance):
    class Engine:
        def session(self):
            raise AssertionError("must not load GPU when all audio failed")

    utterance.audio_path.unlink()
    rows = list(infer_hypotheses("fixture", [utterance], "whisper", Engine()))
    assert rows[0]["error"]["type"] == "FileNotFoundError"


def test_decision_adapter_failure_does_not_mutate_off_row(utterance):
    def decision(rich, ctx):
        rich.base.text = "mutated"
        raise RuntimeError("decision failed")

    rows = list(evaluate_pair("fixture", utterance, "whisper", saved(utterance),
                              {"production": ContextBundle([Term("AuthProvider", ["auth provider"], kind="identifier")])},
                              decision=decision))
    assert rows[1]["text"] == "rename AuthProvider"
    assert rows[2]["status"] == "error"
    assert rows[2]["metrics"]["target_count"] == 1


def test_saved_reference_mismatch_is_not_scored_as_valid_pair(utterance):
    row = saved(utterance)
    row["reference"] = "a different clip"
    result = next(evaluate_pair("fixture", utterance, "whisper", row, {}, replay=True))
    assert result["status"] == "error"
    assert result["error"]["type"] == "ReferenceMismatch"


def test_cli_saved_cloud_rows_end_to_end_with_missing_clip_denominator(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts" / "eval_sprint2.py"
    spec = importlib.util.spec_from_file_location("eval_sprint2_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps({
        "id": str(i), "audio": "clip.wav", "text": "rename AuthProvider",
        "target_terms": ["AuthProvider"], "split": "test"}) for i in range(2)) + "\n",
                        encoding="utf-8")
    hypotheses = tmp_path / "hypotheses.jsonl"
    hypotheses.write_text(json.dumps({"dataset": "test", "id": "0", "backend": "cloud",
                                     "status": "ok", "heard_text": "rename AuthProvider"}),
                          encoding="utf-8")
    marker = tmp_path / "READY.json"
    marker.write_text(json.dumps({"ready": True, "manifest": "manifest.jsonl"}),
                      encoding="utf-8")
    assert module.main(["--ready", f"test={marker}", "--output", str(tmp_path / "output"),
                        "--hypotheses", str(hypotheses), "--backends", "cloud",
                        "--split", "test"]) == 0
    result = json.loads((tmp_path / "output" / "summary.json").read_text(encoding="utf-8"))
    assert len(result["groups"]) == 2
    assert all(g["attempted"] == 2 and g["failed"] == 1 for g in result["groups"])
    assert all(g["full_denominator"]["target_count"] == 2 for g in result["groups"])
    assert all(g["latency_ms"]["fresh_composed"]["count"] == 0 for g in result["groups"])
    hypotheses.write_text("\n".join(json.dumps({
        "dataset": "test", "id": str(i), "backend": "whisper", "status": "ok",
        "heard_text": "rename AuthProvider"}) for i in range(2)), encoding="utf-8")

    def forbidden_inference(*args):
        raise AssertionError("reused selected rows must not initialize ASR")

    module.make_engine = forbidden_inference
    assert module.main(["--ready", f"test={marker}", "--output", str(tmp_path / "reused"),
                        "--reuse-hypotheses", str(hypotheses), "--backends", "whisper",
                        "--default-context-label", "scenario", "--scope", "target-selected",
                        "--split", "test"]) == 0
    reused = json.loads((tmp_path / "reused" / "summary.json").read_text(encoding="utf-8"))
    assert all(g["successful"] == 2 for g in reused["groups"])
    assert {g["context"] for g in reused["groups"]} == {"raw", "scenario"}
    assert reused["selection"]["test"]["scope"] == "target-selected"
    marker.write_text('{"ready":false}', encoding="utf-8")
    with pytest.raises(ValueError, match="not ready"):
        module.ready_manifest(marker)


def test_summary_keeps_dev_and_holdout_separate(utterance):
    dev = next(evaluate_pair("fixture", utterance, "whisper", saved(utterance), {}))
    test = {**dev, "id": "test-clip", "split": "test"}
    groups = summarize([dev, test])["groups"]
    assert {group["split"] for group in groups} == {"dev", "test"}
    assert all(group["attempted"] == 1 for group in groups)


def test_named_decisions_have_independent_groups(utterance):
    rows = list(evaluate_pair(
        "fixture", utterance, "whisper", saved(utterance),
        {"production": ContextBundle([Term("AuthProvider", ["auth provider"])])},
        decision={"heard-first": lambda rich, ctx: rich.base.text,
                  "trained-prototype": lambda rich, ctx: rich.plain()}))
    groups = {group["decision"]: group for group in summarize(rows)["groups"]
              if group["context"] == "production"}
    assert groups["heard-first"]["full_denominator"]["target_hits"] == 0
    assert groups["trained-prototype"]["full_denominator"]["target_hits"] == 1
    assert groups["off"]["proposed_spans"] == 1


def test_gpu_admission_failure_has_wait_timing_not_acoustic_timing(utterance, monkeypatch):
    import contextvoice.util

    @contextmanager
    def busy_gpu(timeout):
        raise TimeoutError("busy")
        yield

    class Engine:
        effective_device = "cuda"
        lock_timeout = 0

        def session(self):
            raise AssertionError("busy lock must prevent model allocation")

    monkeypatch.setattr(contextvoice.util, "gpu_lock", busy_gpu)
    rows = list(infer_hypotheses("fixture", [utterance], "whisper", Engine(),
                                audio_loader=lambda path: ("audio", 2)))
    assert rows[0]["status"] == "error"
    assert rows[0]["session"]["gpu_wait_ms"] >= 0
    assert rows[0]["session"]["model_load_ms"] is None
    assert "asr" not in rows[0]["timings_ms"]
    scored = list(evaluate_pair("fixture", utterance, "whisper", rows[0], {}))
    group = summarize(scored)["groups"][0]
    assert group["acoustic_wer_micro_successful"] is None
    assert group["gpu_session_ms"]["gpu_wait_ms"]["count"] == 1


def test_frozen_fa_inventory_survives_ranked_vocabulary_changes(utterance):
    row = saved(utterance, "Claude NewIdentifier")
    views = {"production": ContextBundle([Term("Claude")]),
             "ranked": ContextBundle([Term("NewIdentifier")])}
    results = list(evaluate_pair("fixture", utterance, "whisper", row, views,
                                 fa_inventory=["Claude"]))
    assert [result["metrics"]["term_fa"] for result in results] == [1, 1, 1]
    assert all(result["context_terms"] == ["Claude"] for result in results)
    assert all(result["fa_inventory_scope"] == "fixed supplied inventory" for result in results)
    unknown = next(evaluate_pair("fixture", utterance, "whisper", row, views,
                                fa_inventory=[], fa_inventory_error={"type": "MissingInventory"}))
    assert unknown["metrics"]["term_fa"] is None


def test_choice_resolver_uses_frozen_limits_and_only_anchored_spans(monkeypatch):
    calls = []
    limits = SimpleNamespace(tag="s2-hard-eval", budget_usd=2.0)
    base = " Please NXD, now. "
    term = Term("NXT")
    rich = RichTranscript(base=Transcript(base), spans=[
        Span(" Please ", 0, 1, [Candidate(" Please ", 1)]),
        Span("NXD", 1, 2, [Candidate("NXD", 1), Candidate("NXT", .8, "context", term)]),
        Span(", now. ", 2, 3, [Candidate(", now. ", 1)]),
    ])

    def evidence(rich, ranges, support, config):
        return SimpleNamespace(rich=rich, ranges=ranges, support=support)

    def resolve(evidence, context, model, **kwargs):
        calls.append(kwargs)
        assert evidence.ranges == [(8, 11)]
        assert kwargs["limits"] is limits
        assert kwargs["limits"].tag == "s2-hard-eval" and kwargs["limits"].budget_usd == 2.0
        assert kwargs["structured"] is True
        assert model == "openai/gpt-6-luna"
        return SimpleNamespace(text=" Please NXT, now. ", status="selected", cost_usd=.001,
                               latency_ms=123, choices=[1], guarded_choices=0, returned_model=model)

    controls = SimpleNamespace(LexicalRich=evidence, LexicalConfig=lambda: None,
                               resolve_choices=resolve)
    policy = choice_resolver("openai/gpt-6-luna", limits=limits, controls=controls)
    result = policy(rich, ContextBundle([term]))
    assert result.text == " Please NXT, now. "
    assert result.metadata["candidate_slots"] == 1
    assert result.metadata["llm_calls"] == 1 and len(calls) == 1
    monkeypatch.setattr("contextvoice.eval.sprint2.time.monotonic", lambda: 10)
    expired = choice_resolver("openai/gpt-6-luna", limits=limits, controls=controls, deadline=10)
    with pytest.raises(ResolverDeadline):
        expired(rich, ContextBundle([term]))
    assert len(calls) == 1


