"""Round-two regressions for hardened contracts; no inference or network."""

import copy
import json
from dataclasses import FrozenInstanceError

import pytest

from contextvoice.eval import aggregate_reports, evaluate, write_report
from contextvoice.eval.manifest import ManifestError, load_manifest


def oracle(utterance, context):
    """Intentionally cheating fake pipeline, never an acceptable speech benchmark."""
    return utterance.text


def scripted(request, context):
    """Explicit fixture answers; scoring truth is not read from inference input."""
    return {
        "fixture-1": "rename useState in AuthProvider.tsx",
        "fixture-2": "keep useStateful",
        "fixture-3": "call parseURL",
    }[request.id]


def test_utterance_reference_oracle_fails_on_silent_inputs(dataset_factory, silent_loader):
    report = evaluate(
        dataset_factory(),
        oracle,
        input_mode="utterance",
        audio_loader=silent_loader,
    )
    summary = report["summary"]
    assert (summary["term_acc"], summary["wer"], summary["coverage"]) == (None, None, 0)
    assert summary["failures_by_stage"] == {"pipeline": 3}
    assert all(row["error"]["type"] == "AttributeError" for row in report["utterances"])
    assert report["measurement"]["reference_exposure"] == "withheld"


def test_file_adapter_contract_withholds_reference(dataset_factory, silent_loader):
    seen = []

    def adapter(request, context):
        seen.append(request)
        with pytest.raises(FrozenInstanceError):
            request.id = "changed"
        return ""

    report = evaluate(
        dataset_factory(),
        adapter,
        input_mode="utterance",
        audio_loader=silent_loader,
    )
    assert report["summary"]["succeeded"] == 3
    assert seen
    assert all(
        not hasattr(request, key)
        for request in seen
        for key in ("text", "spoken", "target_terms", "reference", "root", "context_path", "__dict__")
    )


def test_audio_mode_withholds_reference_fields(dataset_factory, silent_loader):
    seen = []

    def pipeline(audio, context):
        seen.append(audio)
        return ""

    report = evaluate(dataset_factory(), pipeline, audio_loader=silent_loader)
    assert report["summary"]["succeeded"] == 3
    assert all(audio.dtype.name == "float32" and audio.shape == (4_000,) for audio in seen)
    assert all(not hasattr(audio, "text") for audio in seen)


def report_files(review_root, report, other=None):
    first, _ = write_report(report, review_root / "reports")
    second, _ = write_report(
        other if other is not None else copy.deepcopy(report), review_root / "reports"
    )
    return first, second


def test_duplicate_path_and_run_id_guards_detect_copied_run(
    review_root, dataset_factory, silent_loader
):
    report = evaluate(dataset_factory(), scripted, input_mode="utterance", audio_loader=silent_loader)
    first, second = report_files(review_root, report)
    with pytest.raises(ValueError, match="duplicate run_id"):
        aggregate_reports([first, second])
    with pytest.raises(ValueError, match="duplicate report paths"):
        aggregate_reports([first, first])


def test_aggregate_rejects_forged_counts(review_root, dataset_factory, silent_loader):
    report = evaluate(dataset_factory(), scripted, input_mode="utterance", audio_loader=silent_loader)
    report["utterances"][0]["metrics"]["target_hits"] = 999
    path, _ = write_report(report, review_root / "forged")
    with pytest.raises(ValueError):
        aggregate_reports([path])


def test_aggregate_rejects_unknown_status(review_root, dataset_factory, silent_loader):
    report = evaluate(dataset_factory(), scripted, input_mode="utterance", audio_loader=silent_loader)
    report["utterances"][1]["status"] = "discarded"
    path = review_root / "unknown-status.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        aggregate_reports([path])


def test_aggregate_rejects_incompatible_wer_policies(review_root, dataset_factory, silent_loader):
    report = evaluate(dataset_factory(), scripted, input_mode="utterance", audio_loader=silent_loader)
    other = copy.deepcopy(report)
    other["measurement"]["wer_normalization"] = "case_sensitive_keep_punctuation"
    paths = report_files(review_root, report, other)
    with pytest.raises(ValueError):
        aggregate_reports(list(paths))


def test_aggregate_source_provenance_preserves_measurement_policy(
    review_root,
    dataset_factory,
    silent_loader,
):
    report = evaluate(dataset_factory(), scripted, input_mode="utterance", audio_loader=silent_loader)
    path, _ = write_report(report, review_root / "reports")
    pooled = aggregate_reports([path])
    assert pooled["measurement"]["wer_normalization"] == report["measurement"]["wer_normalization"]
    assert pooled["sources"][0]["measurement"] == report["measurement"]
    assert pooled["sources"][0]["provenance"] == report["provenance"]


def test_context_target_invariant_is_enforced(
    review_root,
    dataset_factory,
    manifest_rows,
    silent_loader,
):
    dataset = dataset_factory([manifest_rows[0]])
    (review_root / "contexts" / "fixture.json").write_text('{"terms": []}', encoding="utf-8")
    calls = []
    report = evaluate(dataset, lambda a, c: calls.append(a), audio_loader=silent_loader)
    assert calls == []
    assert report["summary"]["succeeded"] == 0
    assert report["utterances"][0]["error"]["stage"] == "prepare"


def test_absent_context_is_labelled_control_and_strict_rejects_it(
    dataset_factory, manifest_rows, silent_loader
):
    row = {**manifest_rows[0], "context_id": None}
    dataset = dataset_factory([row])
    report = evaluate(
        dataset,
        scripted,
        input_mode="utterance",
        audio_loader=silent_loader,
    )
    summary = report["summary"]
    assert (summary["term_acc"], summary["term_fa"]) == (1, 0)
    assert report["utterances"][0]["context_condition"] == "no_context_control"
    assert summary["targets_absent_from_context"] == 2
    strict = evaluate(dataset, scripted, input_mode="utterance", audio_loader=silent_loader,
                      context_policy="strict")
    assert strict["summary"]["failures_by_stage"] == {"prepare": 1}


def test_context_changes_affect_scores_without_manifest_hash_change(
    review_root,
    dataset_factory,
    silent_loader,
):
    dataset = dataset_factory()
    options = {"audio_loader": silent_loader, "context_policy": "diagnostic",
               "experiment_label": "changed-context-control"}
    first = evaluate(dataset, lambda a, c: "Redux", **options)
    (review_root / "contexts" / "fixture.json").write_text('{"terms": []}', encoding="utf-8")
    second = evaluate(dataset, lambda a, c: "Redux", **options)
    assert first["manifest_sha256"] == second["manifest_sha256"]
    assert (first["summary"]["term_fa"], second["summary"]["term_fa"]) == (1, 0)
    assert first["measurement"] == second["measurement"]
    assert first["utterances"][0]["context_sha256"] != second["utterances"][0]["context_sha256"]
    assert second["summary"]["targets_absent_from_context"] == 3


def test_undeclared_execution_is_explicitly_unknown(dataset_factory, silent_loader):
    outputs = ["rename useState in AuthProvider.tsx", "keep useStateful Redux", "call parseUrl"]
    reports = []
    for _ in range(2):
        replay = iter(outputs)
        reports.append(
            evaluate(
                dataset_factory(),
                lambda a, c, replay=replay: next(replay),
                audio_loader=silent_loader,
            )
        )
    assert reports[0]["measurement"] == reports[1]["measurement"]
    for report in reports:
        summary = report["summary"]
        assert (summary["term_acc"], summary["term_fa"], summary["wer"]) == (2 / 3, 1 / 3, 1 / 8)
        assert summary["stage_latencies_ms"] == {}
    for key in ("cache_mode", "startup_mode", "execution_mode"):
        assert reports[0]["provenance"][key] == "unknown"
        assert all(row["execution"][key] == "unknown" for row in reports[0]["utterances"])
    assert reports[0]["provenance"]["evidence"] == "caller_declarations_not_independent_execution_proof"


@pytest.mark.parametrize(
    "patch",
    [
        {"audio": "../outside.wav"},
        {"audio": "audio/fixture-1.wav:stream"},
        {"target_terms": ["useState", "useState"]},
        {"target_terms": ["UseState"]},
        {"context_id": "../fixture"},
        {"duration_s": True},
        {"duration_s": float("inf")},
        {"unknown": "hidden"},
    ],
)
def test_hidden_invalid_row_cannot_escape_split_and_limit(review_root, manifest_rows, patch):
    rows = [manifest_rows[0], {**manifest_rows[2], **patch}]
    path = review_root / "manifest.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    with pytest.raises(ManifestError):
        load_manifest(path, split="test", limit=1)


def test_failed_rows_do_not_turn_into_quality_success_after_pooling(
    review_root,
    dataset_factory,
    silent_loader,
):
    def broken(audio, context):
        raise RuntimeError("fake pipeline unavailable")

    good = evaluate(dataset_factory(), scripted, input_mode="utterance", audio_loader=silent_loader)
    bad = evaluate(dataset_factory(), broken, audio_loader=silent_loader)
    paths = report_files(review_root, good, bad)
    summary = aggregate_reports(list(paths))["summary"]
    assert (summary["attempted"], summary["succeeded"], summary["failed"]) == (6, 3, 3)
    assert summary["coverage"] == 0.5
    assert summary["term_acc"] == 1
    assert summary["attempted_target_recall_lower_bound"] == 0.5
    assert summary["failures_by_stage"] == {"pipeline": 3}
