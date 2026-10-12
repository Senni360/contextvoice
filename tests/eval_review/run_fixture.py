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
    root = Path(r"D:\contextvoice-data\runs\review-eval-data2")
    dataset = load_manifest(fixture.build_fixture(root / "silent-fixture"))
    runs = []
    for index in range(10):
        report = evaluate(
            dataset,
            fixture.fixture_pipeline,
            input_mode="utterance",
            name=f"review-scripted-{'first' if index == 0 else 'warm'}-{index}",
            provenance={
                "benchmark_eligibility": "fixture", "execution_mode": "scripted",
                "cache_mode": "unknown", "startup_mode": "cold" if index == 0 else "warm",
                "startup_scope": "first_evaluate_in_process_not_model_construction",
            },
        )
        report["measurement"].update(
            {
                "benchmark_kind": "scripted_silent_fixture_not_speech_quality",
            }
        )
        path, _ = write_report(report, root / "reports")
        runs.append({"path": str(path), "summary": report["summary"]})

    oracle = evaluate(
        dataset,
        lambda utterance, context: utterance.text,
        input_mode="utterance",
        name="review-reference-oracle-not-model-quality",
        provenance={"benchmark_eligibility": "fixture", "execution_mode": "scripted",
                    "startup_mode": "warm"},
    )
    oracle["measurement"].update(
        {
            "benchmark_kind": "reference_copy_blocked_adversarial_test_not_speech_quality",
        }
    )
    oracle_path, _ = write_report(oracle, root / "reports")

    assert oracle["summary"]["succeeded"] == 0
    assert oracle["summary"]["failures_by_stage"] == {"pipeline": 3}
    forged = copy.deepcopy(report)
    forged["name"] = "review-forged-counts-invalid-input"
    forged["utterances"][0]["metrics"]["target_hits"] = 999
    forged_path, _ = write_report(forged, root / "adversarial")
    try:
        aggregate_reports([forged_path])
    except ValueError as exc:
        forged_rejection = str(exc)
    else:
        raise AssertionError("Forged counts accepted")

    bad_status = copy.deepcopy(report)
    bad_status["name"] = "review-unknown-status-invalid-input"
    bad_status["utterances"][1]["status"] = "discarded"
    status_path = root / "adversarial" / "unknown-status.json"
    status_path.write_text(json.dumps(bad_status), encoding="utf-8")
    try:
        aggregate_reports([status_path])
    except ValueError as exc:
        status_rejection = str(exc)
    else:
        raise AssertionError("Unknown status accepted")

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
        "forged_aggregate_rejection": forged_rejection,
        "unknown_status_aggregate_rejection": status_rejection,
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
                "forged_aggregate_rejection": forged_rejection,
                "unknown_status_aggregate_rejection": status_rejection,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
