"""Measure only the main silent/scripted fixture; persist all artifacts on D:."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

from contextvoice.eval import aggregate_reports, evaluate, load_manifest, write_report


def main():
    repo = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "review_main_fixture", repo / "scripts/eval_fixture.py"
    )
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    root = Path(r"D:\contextvoice-data\runs\review-eval")
    dataset = load_manifest(fixture.build_fixture(root / "silent-fixture"))
    runs = []
    for index in range(10):
        report = evaluate(
            dataset,
            fixture.fixture_pipeline,
            input_mode="utterance",
            name=f"review-scripted-{'first' if index == 0 else 'warm'}-{index}",
        )
        report["measurement"].update(
            {
                "benchmark_kind": "scripted_silent_fixture_not_speech_quality",
                "startup_mode": "first_evaluate_in_process" if index == 0 else "same_process_warm",
                "cache_mode": "scripted_outputs_no_model_execution",
                "pipeline_id": "scripts.eval_fixture:fixture_pipeline",
                "model_execution": False,
            }
        )
        path, _ = write_report(report, root / "reports")
        runs.append({"path": str(path), "summary": report["summary"]})

    oracle = evaluate(
        dataset,
        lambda utterance, context: utterance.text,
        input_mode="utterance",
        name="review-reference-oracle-not-model-quality",
    )
    oracle["measurement"].update(
        {
            "benchmark_kind": "reference_leak_adversarial_test_not_speech_quality",
            "startup_mode": "same_process_warm",
            "cache_mode": "copies_reference_no_model_execution",
            "model_execution": False,
        }
    )
    oracle_path, _ = write_report(oracle, root / "reports")

    forged = copy.deepcopy(oracle)
    forged["name"] = "review-forged-counts-invalid-input"
    forged["utterances"][0]["metrics"]["target_hits"] = 999
    forged_path, _ = write_report(forged, root / "adversarial")
    forged_pooled = aggregate_reports([forged_path])

    bad_status = copy.deepcopy(oracle)
    bad_status["name"] = "review-unknown-status-invalid-input"
    bad_status["utterances"][1]["status"] = "discarded"
    status_path = root / "adversarial" / "unknown-status.json"
    status_path.write_text(json.dumps(bad_status), encoding="utf-8")
    status_pooled = aggregate_reports([status_path])

    warm_total_ms = sum(run["summary"]["timings_ms"]["total"]["mean"] * 3 for run in runs[1:])
    evidence = {
        "warning": "Silence plus scripted outputs only; no speech/model/GPU benchmark.",
        "scripted_runs": runs,
        "first_total_mean_ms": runs[0]["summary"]["timings_ms"]["total"]["mean"],
        "warm_runs": 9,
        "warm_utterances": 27,
        "warm_total_mean_ms": warm_total_ms / 27,
        "warm_total_rtf": warm_total_ms / 1000 / (27 * 0.25),
        "oracle_path": str(oracle_path),
        "oracle_summary": oracle["summary"],
        "forged_aggregate_summary": forged_pooled["summary"],
        "unknown_status_aggregate_summary": status_pooled["summary"],
        "spend_usd": 0,
        "model_calls": 0,
        "gpu_calls": 0,
    }
    evidence_path = root / "fixture-evidence.json"
    evidence_path.write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "evidence": str(evidence_path),
                "scripted_quality": {
                    key: runs[0]["summary"][key]
                    for key in ("term_acc", "term_fa", "wer", "coverage")
                },
                "first_total_mean_ms": evidence["first_total_mean_ms"],
                "warm_total_mean_ms": evidence["warm_total_mean_ms"],
                "warm_total_rtf": evidence["warm_total_rtf"],
                "oracle_term_acc": oracle["summary"]["term_acc"],
                "oracle_wer": oracle["summary"]["wer"],
                "forged_aggregate_term_acc": forged_pooled["summary"]["term_acc"],
                "unknown_status_failed": status_pooled["summary"]["failed"],
                "unknown_status_failures_by_stage": status_pooled["summary"]["failures_by_stage"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
