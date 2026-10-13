"""Offline contracts that protect paired comparisons and downstream heard-text reuse."""

import importlib.util
import json
from contextlib import contextmanager
from pathlib import Path

import pytest

from contextvoice.eval.manifest import Utterance
from contextvoice.eval.sprint2 import (
    audio_hash,
    context_views,
    evaluate_pair,
    hypothesis_row,
    index_hypotheses,
    infer_hypotheses,
    restored_transcript,
    summarize,
)
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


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

    rows = list(infer_hypotheses("fixture", [utterance], "whisper", engine,
                                audio_loader=loader, on_row=publish))
    assert rows[0]["status"] == "ok"
    assert rows[0]["reference"] == utterance.text
    assert rows[0]["speaker"] == "speaker"
    assert restored_transcript(rows[0]).words[0].prob == .9
    assert engine.sessions == 1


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
    marker.write_text('{"ready":false}', encoding="utf-8")
    with pytest.raises(ValueError, match="not ready"):
        module.ready_manifest(marker)


