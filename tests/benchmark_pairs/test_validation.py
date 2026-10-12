"""Companion import contracts; all generated hypotheses are scripted test artifacts."""

import copy
import json

import pytest

from tests.benchmark_pairs.test_scoring import hear_fixture, scorer, write_jsonl


@pytest.mark.parametrize("adapter", ["evaluation", "baseline_run", "output_jsonl"])
@pytest.mark.parametrize("declaration", [
    {"provenance": {"execution_mode": "scripted"}},
    {"measurement": {"benchmark_eligibility": "fixture"}},
    {"run_provenance": {"benchmark_eligibility": "fixture"}},
    {"execution": {"execution_mode": "scripted"}},
    {"measurement": scorer.SCRIPTED},
])
def test_fixture_opt_in_at_each_adapter_boundary(tmp_path, adapter, declaration):
    dataset, report, rows = hear_fixture(tmp_path)
    if adapter == "output_jsonl":
        rows[0].update(declaration)
        report = tmp_path / "fixture.jsonl"
        write_jsonl(report, rows)
    elif adapter == "baseline_run":
        log = tmp_path / "fixture.jsonl"
        write_jsonl(log, rows)
        report.write_text(json.dumps({"kind": adapter, "metadata": declaration, "results": [
            {"dataset": dataset.name, "variant": "plain", "records": log.name}]}),
            encoding="utf-8")
    else:
        report.write_text(json.dumps({"kind": adapter, "utterances": rows, **declaration}),
                          encoding="utf-8")
    with pytest.raises(ValueError, match="requires --scripted"):
        scorer.build_report(dataset, [report], benchmark="hearincontext", draws=10)
    result = scorer.build_report(dataset, [report], benchmark="hearincontext", draws=10,
                                 scripted=True)
    assert result["measurement"] == scorer.SCRIPTED
    assert result["reports"][0]["conditions"]["C3"]["lexical_term_acc_case_insensitive"] == 1


@pytest.mark.parametrize("defect", [
    "no_error", "unstructured_error", "scored_failure", "success_error", "forged_metrics",
    "missing_metrics", "missing_duration", "unknown_status", "duplicate_target", "bad_cache",
])
def test_invalid_rows_refused_before_cli_output(tmp_path, defect):
    dataset, report, rows = hear_fixture(tmp_path)
    row = rows[0]
    if defect in {"no_error", "unstructured_error", "scored_failure"}:
        row.update(status="error", error={"stage": "asr", "type": "RuntimeError",
                                           "message": "scripted failure"})
        if defect != "scored_failure":
            row.update(metrics=None, hypothesis=None)
        if defect == "no_error":
            row["error"] = None
        elif defect == "unstructured_error":
            row["error"] = {"stage": "asr"}
    elif defect == "success_error":
        row["error"] = {"stage": "asr", "type": "RuntimeError", "message": "failure"}
    elif defect == "forged_metrics":
        row["metrics"]["target_hits"] = 999
    elif defect == "missing_metrics":
        del row["metrics"]
    elif defect == "missing_duration":
        del row["audio_duration_s"]
    elif defect == "unknown_status":
        row["status"] = "discarded"
    elif defect == "duplicate_target":
        row["target_terms"] = ["Erie", "Erie"]
    else:
        row["cache_replay"] = "false"
    report.write_text(json.dumps({"kind": "evaluation", "utterances": rows}), encoding="utf-8")
    destination = tmp_path / "rejected.json"
    with pytest.raises(SystemExit) as exc:
        scorer.main(["--dataset", str(dataset), "--benchmark", "hearincontext",
                     "--reports", str(report), "--output", str(destination), "--scripted"])
    assert exc.value.code == 2
    assert not destination.exists()


@pytest.mark.parametrize("adapter", ["evaluation", "baseline_run"])
def test_execution_and_reference_safety_metadata_retained_losslessly(tmp_path, adapter):
    dataset, report, rows = hear_fixture(tmp_path)
    provenance = {"execution_mode": "scripted", "startup_mode": "warm", "cache_mode": "mixed",
                  "model": "fixture", "benchmark_eligibility": "fixture", "checkpoint": "hash"}
    measurement = {"reference_exposure": "withheld", "context_policy": "strict",
                   "experiment_label": "regression", "benchmark_eligibility": "fixture"}
    rows[0].update(run_provenance=provenance,
                   execution={"execution_mode": "scripted", "cache_mode": "cached",
                              "startup_mode": "warm"},
                   audio_sha256="audio-hash", context_sha256="context-hash",
                   stages={"asr": {"cache_hit": True, "historical_created_at": "old"}},
                   cache_replay=True, fresh_end_to_end_ms=99)
    before = copy.deepcopy(rows[0])
    body = {"kind": adapter, "provenance": provenance, "measurement": measurement,
            "metadata": {"config": {"model": "declared-fixture", "seed": 42}}, "run_id": "run"}
    if adapter == "evaluation":
        body["utterances"] = rows
    else:
        log = tmp_path / "rows.jsonl"
        write_jsonl(log, rows)
        body["results"] = [{"dataset": dataset.name, "variant": "plain", "records": log.name,
                            "provenance": provenance, "measurement": measurement}]
    report.write_text(json.dumps(body), encoding="utf-8")
    result = scorer.build_report(dataset, [report], benchmark="hearincontext", draws=10,
                                 scripted=True)["reports"][0]
    assert result["source"]["provenance"] == provenance
    assert result["source"]["measurement"] == measurement
    assert result["source"]["metadata"] == body["metadata"]
    assert result["source"]["run_id"] == "run"
    imported = result["rows"][0]
    for key, value in before.items():
        assert imported["output_metadata"][key] == value
    assert imported["execution_classification"]["reference_exposure"] == "withheld"
    assert result["summary"]["fresh_end_to_end_ms"]["count"] == 0
    assert {g["classification"]["cache_mode"] for g in result["execution_groups"]} == {
        "mixed", "cached"}


def test_unknown_legacy_execution_is_not_guessed(tmp_path):
    dataset, report, _ = hear_fixture(tmp_path)
    result = scorer.build_report(dataset, [report], benchmark="hearincontext", draws=10,
                                 scripted=True)["reports"][0]
    assert result["source"]["execution_classification"]["execution_mode"] == "unknown"
    assert result["source"]["execution_classification"]["startup_mode"] == "unknown"
    assert result["rows"][0]["cache_replay"] is None
    assert result["summary"]["cache_replay_unknown_rows"] == 32
    assert result["summary"]["metric_validation_counts"] == {
        "reference_hypothesis_only_FA_completeness_unverified": 32}


def test_report_cached_declaration_excludes_fresh_timing(tmp_path):
    dataset, report, rows = hear_fixture(tmp_path)
    rows[0].update(cache_replay=False, fresh_end_to_end_ms=99)
    report.write_text(json.dumps({"kind": "evaluation", "utterances": rows,
                                 "provenance": {"cache_mode": "cached"}}), encoding="utf-8")
    result = scorer.build_report(dataset, [report], benchmark="hearincontext", draws=10,
                                 scripted=True)["reports"][0]
    assert result["summary"]["fresh_end_to_end_ms"]["count"] == 0
    assert result["rows"][0]["output_metadata"]["fresh_end_to_end_ms"] == 99
