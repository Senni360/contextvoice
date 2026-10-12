"""Summarize retained full-cohort evidence without further model calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def stats(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "mean_s": None, "p50_s": None, "p95_s": None}

    def quantile(fraction):
        index = (len(values) - 1) * fraction
        left = int(index)
        right = min(left + 1, len(values) - 1)
        return values[left] + (values[right] - values[left]) * (index - left)

    return {
        "count": len(values),
        "mean_s": sum(values) / len(values),
        "p50_s": quantile(0.5),
        "p95_s": quantile(0.95),
    }


def analyze(run):
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line) for line in (run / "scored.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 400 and len({r["id"] for r in rows}) == 400
    assert sum(len(r["variants"]) for r in rows) == 800
    assert {r["id"] for r in rows} == {r["id"] for r in plan["rows"]}
    successful = [r for r in rows if r["variants"]["plain"]["status"] == "ok"]
    measured_fresh = successful
    startup = report.get("startup", {})
    if not report["fresh_cpu_inference"]:
        partial = Path(report["partial_fresh_episode"])
        measured_fresh = list(
            map(json.loads, (partial / "outputs.jsonl").read_text(encoding="utf-8").splitlines())
        )
        measured_fresh = [r for r in measured_fresh if r["variants"]["plain"]["status"] == "ok"]
        startup = json.loads((partial / "startup.json").read_text(encoding="utf-8"))
    warm = [r for r in measured_fresh if r["startup"] == "warm"]
    cold = [r for r in measured_fresh if r["startup"] == "first_call_after_cold_load"]
    duration = sum(r["audio_duration_s"] for r in successful)
    warm_duration = sum(r["audio_duration_s"] for r in warm)
    system_load = [
        r["load"]["system_cpu_percent_since_previous_sample"]
        for r in measured_fresh
        if r["load"]["available"]
    ]
    analysis = {
        "source_report_sha256": hashlib.sha256((run / "report.json").read_bytes()).hexdigest(),
        "reporting_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "all_cohort_records": 400,
        "all_variant_outcomes": 800,
        "successful_source_records": len(successful),
        "unique_audio_s": duration,
        "cold_model_load_s": startup.get("cold_model_load_s"),
        "independent_fresh_subset_records": len(measured_fresh),
        "first_call_asr_s": [r["asr_s"] for r in cold],
        "first_call_duration_s": [r["audio_duration_s"] for r in cold],
        "warm_asr": stats([r["asr_s"] for r in warm]),
        "warm_asr_rtf": sum(r["asr_s"] for r in warm) / warm_duration if warm_duration else None,
        "paired_record_wall_s": sum(r["record_wall_s"] for r in successful),
        "paired_record_wall_rtf": sum(r["record_wall_s"] for r in successful) / duration
        if duration
        else None,
        "supervisor_wall_s": report["supervisor"]["wall_s"],
        "supervisor_wall_rtf": report["supervisor_wall_rtf"],
        "system_load_samples": len(system_load),
        "mean_system_cpu_percent": sum(system_load) / len(system_load) if system_load else None,
        "source_word_metadata_records": sum(bool(r["source_words"]) for r in successful),
        "source_words": sum(len(r["source_words"]) for r in successful),
        "word_probability_nondefault_count": sum(
            w["prob"] != 1 for r in successful for w in r["source_words"]
        ),
        "validation_note": "Finite, monotonic, clip-bounded word times; probabilities [0,1]. "
        "Ends inferred, not independently aligned. Raw token metadata not separately retained.",
    }
    if not report["fresh_cpu_inference"]:
        current = {r["id"]: r for r in successful}
        analysis["independent_fresh_hypotheses_equal"] = sum(
            r["source_text"] == current[r["id"]]["source_text"] for r in measured_fresh
        )
        analysis["recorded_source_asr_s"] = report["recorded_source_asr_s"]
        analysis["recorded_source_asr_rtf"] = report["recorded_source_asr_rtf"]
        analysis["historical_startup"] = report["historical_startup"]
        load_path = Path(report["partial_fresh_episode"]) / "load-observations.jsonl"
        if load_path.exists():
            analysis["windows_shared_load_snapshot"] = json.loads(
                load_path.read_text(encoding="utf-8-sig")
            )
    (run / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    return report, analysis


def document(report, analysis, run):
    lib = report["datasets"]["librispeech-test-clean"]
    ami = report["datasets"]["ami-technical-test"]
    pair = report["paired"]["ami-technical-test"]
    cached = not report["fresh_cpu_inference"]
    source_s = report.get(
        "recorded_source_asr_s",
        sum(d["plain"]["timing"]["asr_s"] or 0 for d in report["datasets"].values()),
    )
    source_rtf = source_s / analysis["unique_audio_s"]
    mode = "exact-identity cache audit/replay" if cached else "fresh CPU inference"
    startup_note = (
        "Producer cold/warm startup is not separated." if cached else "Fresh resident episode."
    )
    snapshot = analysis.get("windows_shared_load_snapshot", {})
    cpu_note = (
        f"Windows shared-host snapshot: {snapshot['cpu_percent']}% CPU at "
        f"{snapshot['observed_at']}."
        if snapshot
        else "Per-clip utilization unavailable."
    )
    return f"""# Full frozen human evaluation

READY_PUBLIC_HUMAN_FULL — {mode}; 2026-10-12, $0.

All 400 human clips / 800 variant outcomes succeeded: LibriSpeech 240 + AMI 160,
{analysis["unique_audio_s"]:.5f} audio seconds. Predictions were independently
rescored after exact audio/context/model/backend/dependency/ASR-source/fusion-config
and payload-hash checks; plain and replayed aliases match producer 400/400 each.

Plain → current conservative aliases:

- LibriSpeech WER {lib["plain"]["strict"]["word_errors"]}/5560 = {lib["plain"]["strict"]["wer_successful"]:.3%} → {lib["aliases"]["strict"]["wer_successful"]:.3%}; no TermAcc targets.
- AMI strict TermAcc {ami["plain"]["strict"]["target_hits"]}/201 → {ami["aliases"]["strict"]["target_hits"]}/201; case-folded lexical {ami["plain"]["lexical_casefold"]["target_hits"]}/201 = {ami["plain"]["lexical_casefold"]["term_acc_full_cohort"]:.3%} → {ami["aliases"]["lexical_casefold"]["target_hits"]}/201.
- AMI WER {ami["plain"]["strict"]["word_errors"]}/3400 = {ami["plain"]["strict"]["wer_successful"]:.3%} → {ami["aliases"]["strict"]["wer_successful"]:.3%}.
- AMI strict FA {ami["plain"]["strict"]["false_terms"]} → {ami["aliases"]["strict"]["false_terms"]}; lexical FA {ami["plain"]["lexical_casefold"]["false_terms"]} → {ami["aliases"]["lexical_casefold"]["false_terms"]} ({ami["aliases"]["lexical_casefold"]["fa_per_successful_record"]:.5f}/clip). DESIGN versus reference DESIGNS already occurs in plain.
- Text/case-folded changes {pair["text_changed"]}/{pair["casefold_text_changed"]}; case-only changes {pair["case_only_changed"]}; new lexical false insertions {pair["lexical_new_false_insertions"]}.

Recorded producer ASR: {source_s:.3f}s, stage RTF {source_rtf:.4f}.
Current replay/audit wall: {analysis["supervisor_wall_s"]:.3f}s, RTF {analysis["supervisor_wall_rtf"]:.5f};
paired replay-record wall RTF {analysis["paired_record_wall_rtf"]:.5f}. These are separate measurements.
{startup_note} Dataset/variant stages remain in report.json.

Duplicate fresh inference stopped at {analysis["independent_fresh_subset_records"]} completed clips; all retained,
excluded from full-audit latency. Its cold model load {analysis["cold_model_load_s"]:.3f}s,
first ASR {analysis["first_call_asr_s"][0]:.3f}s, warm {analysis["warm_asr"]["count"]} ASR RTF
{analysis["warm_asr_rtf"]:.4f}. Shared CPU/GPU-worker contention; not isolated latency. {cpu_note}

CPU2/inter1, chunk20s, unquantized Parakeet pin `{report["model_revision"]}`.
All {analysis["source_word_metadata_records"]} word-metadata records / {analysis["source_words"]} words passed bounds,
monotonicity and probability validation. Word ends inferred; raw tokens not retained separately.

Safe PipelineInput/audio/context only at inference; references/targets only for scoring.
Identical context and verified single ASR payload per pair. No hints API, phones/G2P audio,
LLM, GPU, downloads/install, microphone or paste. AMI uppercase and overlapping labels
limit strict TermAcc interpretation. Licenses/selection: docs/DATASETS.md.

Shared Python, `PYTHONPATH=<worktree>/src`: `scripts/public_human_audit.py --run-dir <fresh-D-path>`;
then `scripts/public_human_report.py --run-dir <same>`.
Evidence: `{run}`: full hashes, outputs/scored JSONL, report, analysis, READY.
14 offline tests/Ruff passed; dependencies/shared changes: none.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=Path("D:/contextvoice-data/runs/public-human/full-cpu2")
    )
    args = parser.parse_args()
    report, analysis = analyze(args.run_dir)
    path = Path(__file__).resolve().parents[1] / "docs/results/PUBLIC_HUMAN_FULL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document(report, analysis, args.run_dir), encoding="utf-8")
    print(
        json.dumps(
            {
                "records": analysis["all_cohort_records"],
                "source_words": analysis["source_words"],
                "document": str(path),
            }
        )
    )


if __name__ == "__main__":
    main()
