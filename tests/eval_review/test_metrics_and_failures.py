"""Independent adversarial cases for denominators, exact spelling, and coverage."""

import json

import pytest

from contextvoice.eval import PipelineOutput, evaluate, markdown_report
from contextvoice.eval.metrics import contains_term, score_text, word_error_rate
from contextvoice.types import Transcript


@pytest.mark.parametrize(
    ("text", "term", "expected"),
    [
        ("useState()", "useState", True),
        ("useStateful", "useState", False),
        ("UseState", "useState", False),
        ("my_useState", "useState", False),
        ("useState2", "useState", False),
        ("漢useState", "useState", False),
        ("useStateé", "useState", False),
        ("useState-Redux", "useState", True),
        ("obj.useState", "useState", True),
        ("AuthProvider.tsx,", "AuthProvider.tsx", True),
        ("AuthProviderXtsx", "AuthProvider.tsx", False),
        ("AuthProvider.tsx2", "AuthProvider.tsx", False),
        ("useState\nRedux", "useState Redux", False),
        ("useState  Redux", "useState Redux", False),
        ("(useState Redux)", "useState Redux", True),
        ("use C++!", "C++", True),
        ("use C++17", "C++", False),
    ],
)
def test_case_punctuation_and_unicode_boundaries(text, term, expected):
    assert contains_term(text, term) is expected


def test_duplicates_overlap_and_occurrence_policy():
    result = score_text(
        "useState Redux Redux",
        "useState Redux Redux parseURL parseURL",
        ["useState", "Redux", "Redux"],
        ["Redux", "Redux", "parseURL", "parseURL", "useState"],
    )
    assert (result.target_hits, result.target_count, result.term_acc) == (2, 2, 1)
    assert result.false_terms == ["parseURL"]
    assert result.term_fa == 1
    overlapping = score_text("AuthProvider.tsx", "AuthProvider.tsx", ["AuthProvider.tsx", "tsx"])
    assert (overlapping.target_hits, overlapping.target_count) == (2, 2)
    # TermAcc measures distinct names, not recovery of each occurrence.
    occurrence = score_text("Redux Redux", "Redux", ["Redux"])
    assert occurrence.term_acc == 1
    assert occurrence.wer == 0.5


def test_wrong_case_has_zero_wer_but_target_miss_and_case_sensitive_fa():
    result = score_text("call parseURL", "call parseUrl", ["parseURL"], ["parseUrl"])
    assert (result.wer, result.term_acc, result.term_fa) == (0, 0, 1)
    assert result.false_terms == ["parseUrl"]


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("useState Redux", "Redux useState", 1),
        ("useState", "useState Redux parseURL", 2),
        ("", "Redux parseURL", 2),
        ("...", "", 0),
        ("AuthProvider.tsx", "AuthProvidertsx", 0),
        ("use_state", "usestate", 0),
        ("ＵＳＥＳＴＡＴＥ", "usestate", 0),
        ("C++", "C", 1),
    ],
)
def test_hand_computed_wer(reference, hypothesis, expected):
    assert word_error_rate(reference, hypothesis) == expected


def test_micro_wer_and_target_counts_differ_from_macro(
    dataset_factory, manifest_rows, silent_loader
):
    dataset = dataset_factory([manifest_rows[0], manifest_rows[2]])
    outputs = iter(["", "call parseURL"])
    report = evaluate(dataset, lambda a, c: next(outputs), audio_loader=silent_loader)
    rows, summary = report["utterances"], report["summary"]
    assert summary["wer"] == 4 / 6
    assert sum(row["metrics"]["wer"] for row in rows) / 2 == 0.5
    assert summary["term_acc"] == 1 / 3
    assert sum(row["metrics"]["term_acc"] for row in rows) / 2 == 0.5


def test_empty_reference_insertion_uses_corpus_reference_denominator(
    dataset_factory,
    manifest_rows,
    silent_loader,
):
    empty = {**manifest_rows[1], "text": "", "target_terms": []}
    outputs = iter([manifest_rows[0]["text"], "Redux Redux"])
    report = evaluate(
        dataset_factory([manifest_rows[0], empty]),
        lambda a, c: next(outputs),
        audio_loader=silent_loader,
    )
    summary = report["summary"]
    assert (summary["word_errors"], summary["reference_words"], summary["wer"]) == (2, 4, 0.5)
    assert report["utterances"][1]["metrics"]["wer"] == 2


def test_prepare_pipeline_output_failures_are_visible(
    dataset_factory,
    manifest_rows,
    silent_loader,
):
    rows = [*manifest_rows, {**manifest_rows[0], "id": "bad-output"}]
    dataset = dataset_factory(rows)

    def loader(path):
        if path.name == "fixture-2.wav":
            raise OSError("review: unreadable silent fixture")
        return silent_loader(path)

    def pipeline(utterance, context):
        if utterance.id == "fixture-3":
            raise RuntimeError("review: unavailable fake pipeline")
        if utterance.id == "bad-output":
            return None
        return "rename useState in AuthProvider.tsx"

    report = evaluate(dataset, pipeline, input_mode="utterance", audio_loader=loader)
    summary = report["summary"]
    assert (summary["attempted"], summary["succeeded"], summary["failed"]) == (4, 1, 3)
    assert summary["coverage"] == 0.25
    assert summary["term_acc"] == 1
    assert summary["attempted_target_recall_lower_bound"] == 2 / 5
    assert summary["failures_by_stage"] == {"prepare": 1, "pipeline": 1, "output": 1}
    assert summary["timings_ms"]["total"]["count"] == 4
    assert summary["timings_ms"]["pipeline"]["count"] == 3
    text = markdown_report(report)
    assert "failed **3**" in text
    assert "successful utterances only" in text
    assert "failures count as misses" in text


def test_all_failed_is_null_quality_and_zero_recall(dataset_factory, silent_loader):
    def broken(audio, context):
        raise RuntimeError("fake pipeline unavailable")

    summary = evaluate(dataset_factory(), broken, audio_loader=silent_loader)["summary"]
    assert (summary["wer"], summary["term_acc"], summary["term_fa"]) == (None, None, None)
    assert summary["coverage"] == 0
    assert summary["attempted_target_recall_lower_bound"] == 0


def test_missing_stage_is_unmeasured_even_with_transcript_latency(dataset_factory, silent_loader):
    report = evaluate(
        dataset_factory(),
        lambda a, c: Transcript("", latency_ms=321),
        audio_loader=silent_loader,
    )
    assert report["summary"]["stage_latencies_ms"] == {}


def test_mutating_context_does_not_erase_false_alarm_evidence(dataset_factory, silent_loader):
    def pipeline(audio, context):
        context.terms.clear()
        context.summary = "changed by fake pipeline"
        return "Redux Redux"

    report = evaluate(dataset_factory(), pipeline, audio_loader=silent_loader)
    assert all(row["metrics"]["false_terms"] == ["Redux"] for row in report["utterances"])


def test_no_targets_is_null_accuracy(dataset_factory, manifest_rows, silent_loader):
    summary = evaluate(
        dataset_factory([manifest_rows[1]]),
        lambda a, c: "keep useStateful",
        audio_loader=silent_loader,
    )["summary"]
    assert summary["term_acc"] is None
    assert summary["attempted_target_recall_lower_bound"] is None
    assert summary["wer"] == 0


def test_invalid_context_is_error_before_pipeline(review_root, dataset_factory, silent_loader):
    dataset = dataset_factory()
    path = review_root / "contexts" / "fixture.json"
    path.write_text(json.dumps({"terms": [{"text": "Redux", "weight": True}]}))
    called = []
    report = evaluate(dataset, lambda a, c: called.append(True), audio_loader=silent_loader)
    assert called == []
    assert report["summary"]["failures_by_stage"] == {"prepare": 3}


def test_reported_parallel_stages_are_not_added_to_total(
    dataset_factory, manifest_rows, silent_loader
):
    ticks = iter([0, 0, 0.002, 0.002, 0.002, 0.005, 0.007])
    report = evaluate(
        dataset_factory([manifest_rows[0]]),
        lambda a, c: PipelineOutput("rename useState in AuthProvider.tsx", {"asr": 2, "fusion": 2}),
        audio_loader=silent_loader,
        clock=lambda: next(ticks),
    )
    row = report["utterances"][0]
    assert row["timings_ms"]["pipeline"] == pytest.approx(3)
    assert row["timings_ms"]["total"] == pytest.approx(7)
    assert row["rtf"] == pytest.approx(0.028)
    assert report["summary"]["stage_latencies_ms"]["asr"]["source"] == "pipeline_reported"


def test_rtf_weights_duration_and_excludes_unmeasured_stage_rows(dataset_factory):
    import numpy as np

    durations = iter([0.25, 0.5, 0.25])
    outputs = iter(
        [
            PipelineOutput("rename useState in AuthProvider.tsx", {"asr": 10}),
            PipelineOutput("keep useStateful Redux", {"asr": 100}),
            "call parseUrl",
        ]
    )
    ticks = iter(index / 1000 for index in range(30))

    def loader(path):
        duration = next(durations)
        return np.zeros(int(duration * 16_000), dtype=np.float32), duration

    report = evaluate(
        dataset_factory(),
        lambda a, c: next(outputs),
        audio_loader=loader,
        clock=lambda: next(ticks),
    )
    stage = report["summary"]["stage_latencies_ms"]["asr"]
    assert (stage["count"], stage["rtf_count"]) == (2, 2)
    assert stage["rtf"] == pytest.approx(0.110 / 0.75)
    assert stage["rtf"] != pytest.approx((0.010 / 0.25 + 0.100 / 0.5) / 2)
    total = report["summary"]["timings_ms"]["total"]
    assert total["rtf_count"] == 3
    assert total["rtf"] == pytest.approx(0.018 / 1.0)
    assert total["rtf"] != pytest.approx(sum(row["rtf"] for row in report["utterances"]) / 3)
