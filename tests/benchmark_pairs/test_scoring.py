"""Adversarial scoring fixtures: generated reports are SCRIPTED, never ASR results."""

import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "benchmark_pairs_run", Path(__file__).resolve().parents[2] / "scripts/benchmark_pairs_run.py")
scorer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(scorer)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def hear_fixture(tmp_path, parents=2):
    dataset = tmp_path / "hearincontext-english"
    dataset.mkdir()
    manifest, sidecar, output = [], [], []
    for parent in range(parents):
        for branch in ("erie", "eerie"):
            for voice in ("female", "male"):
                for condition in scorer.CONDITIONS:
                    key = f"{parent}-{branch}-{voice}-{condition}"
                    reference = f"Visit {'Erie' if branch == 'erie' else 'eerie'}."
                    targets = ["Erie" if branch == "erie" else "eerie"] if condition == "C3" else []
                    manifest.append({"id": key, "audio": f"audio/{parent}-{voice}.wav",
                                     "text": reference, "target_terms": targets})
                    sidecar.append({"id": key, "upstream": {"parent_id": f"p{parent}",
                        "condition": condition, "branch_word": branch, "tts_gender": voice,
                        "all_group_candidates": ["erie", "eerie"]}})
                    # C0 emits one answer for contradictory references of the SAME waveform.
                    hypothesis = "visit erie." if condition == "C0" else reference.lower()
                    output.append({"id": key, "reference": reference, "target_terms": targets,
                        "hypothesis": hypothesis, "status": "ok", "error": None,
                        "metrics": scorer.score_text(reference, hypothesis, targets).to_dict(),
                        "audio_duration_s": 1, "stage_latencies_ms": {"asr": 10},
                        "timings_ms": {"pipeline": 12}})
    write_jsonl(dataset / "manifest.jsonl", manifest)
    write_jsonl(dataset / "records.jsonl", sidecar)
    report = tmp_path / "scripted.json"
    report.write_text(json.dumps({"kind": "evaluation", "utterances": output}), encoding="utf-8")
    return dataset, report, output


def test_contradictory_homophone_casing_and_competing_errors(tmp_path):
    dataset, report, _ = hear_fixture(tmp_path)
    result = scorer.build_report(dataset, [report], benchmark="hearincontext", draws=100,
                                 scripted=True)
    row = result["reports"][0]
    assert result["measurement"] == "SCRIPTED_TEST_ARTIFACT_NOT_ASR"
    assert row["conditions"]["C3"]["strict_written_term_acc"] == .5
    assert row["conditions"]["C3"]["lexical_term_acc_case_insensitive"] == 1
    assert row["conditions"]["C3"]["branch_recall"] == 1
    assert row["conditions"]["C0"]["branch_recall"] == .5
    assert row["conditions"]["C0"]["competing_branch_error_rate"] == .5
    assert row["conditions"]["C0"]["successful_target_count"] == 0
    assert row["conditions"]["C0"]["strict_written_term_acc"] is None
    assert row["conditions"]["C3"]["wer"] == 0
    delta = row["paired"]["condition_deltas_vs_C0"]["branch_hit"]["C3"]
    assert delta == {"estimate": .5, "ci95": [.5, .5], "parent_groups": 2}
    assert result["bootstrap"]["unit"] == "parent_group"
    assert scorer.lexical_contains("ERIE", "erie")
    assert not scorer.lexical_contains("erieish", "erie")


def test_both_candidates_is_not_exclusive_correct(tmp_path):
    dataset, _, rows = hear_fixture(tmp_path)
    rows[0]["hypothesis"] = "Erie eerie"
    rows[0]["metrics"] = scorer.score_text(rows[0]["reference"], "Erie eerie").to_dict()
    source, _ = scorer.load_dataset(dataset, "hearincontext")
    row = scorer.join_output(source, rows, "hearincontext")[0]
    assert row["branch_hit"] == row["competing_branch_error"] == 1
    assert row["exclusive_branch_correct"] == 0


def test_unpaired_sampling_rejected_or_explicitly_labeled(tmp_path):
    dataset, _, rows = hear_fixture(tmp_path)
    path = tmp_path / "partial.jsonl"
    write_jsonl(path, rows[1:])
    with pytest.raises(ValueError, match="unpaired output sampling"):
        scorer.build_report(dataset, [path], benchmark="hearincontext", draws=20)
    result = scorer.build_report(dataset, [path], benchmark="hearincontext",
                                 allow_unpaired=True, draws=20)["reports"][0]
    assert result["pair_coverage"]["sampling"] == "unpaired_descriptive_only"
    assert result["pair_coverage"]["incomplete_parent_ids"] == ["p0"]
    assert result["paired"]["parent_ids"] == ["p1"]
    assert result["paired"]["conditions"]["branch_hit"]["C0"]["ci95"] is None


def test_errors_exclude_whole_parent_and_preserve_bounds(tmp_path):
    dataset, _, rows = hear_fixture(tmp_path)
    rows[0].update(status="error", hypothesis=None, metrics=None,
                   error={"stage": "pipeline", "type": "RuntimeError", "message": "fixture"})
    path = tmp_path / "error.jsonl"
    write_jsonl(path, rows)
    result = scorer.build_report(dataset, [path], benchmark="hearincontext", draws=20)["reports"][0]
    assert result["pair_coverage"]["failed_parent_ids"] == ["p0"]
    assert result["paired"]["parent_ids"] == ["p1"]
    assert result["conditions"]["C0"]["failed"] == 1
    assert result["conditions"]["C0"]["branch_attempted_recall_lower_bound"] == 3 / 8
    assert result["conditions"]["C0"]["competing_branch_attempted_rate_bounds"] == [4 / 8, 5 / 8]


def test_pair_between_reports_uses_matched_successful_parents(tmp_path):
    dataset, full, rows = hear_fixture(tmp_path)
    subset = tmp_path / "subset.jsonl"
    write_jsonl(subset, [r for r in rows if r["id"].startswith("1-")])
    result = scorer.build_report(dataset, [full, subset], benchmark="hearincontext", draws=20)
    pair = result["between_report_pairs"][0]
    assert pair["matched_parent_ids"] == ["p1"]
    assert pair["excluded_left_parent_ids"] == ["p0"]
    assert pair["condition_deltas"]["branch_hit"]["C3"]["estimate"] == 0
    assert result["reports"][1]["pair_coverage"]["not_attempted_parent_ids"] == ["p0"]


def test_cluster_bootstrap_is_not_row_bootstrap():
    # Four perfectly correlated outcomes per parent: means 0 and 1.
    # Whole-parent resampling must include both extremes, with no invented n=8.
    result = scorer.cluster_estimate([0, 1], seed=42, draws=1000)
    assert result == {"estimate": .5, "ci95": [0, 1], "parent_groups": 2}
    assert result == scorer.cluster_estimate([0, 1], seed=42, draws=1000)
    assert scorer.cluster_estimate([], seed=42, draws=10)["estimate"] is None
    with pytest.raises(ValueError, match="positive"):
        scorer.cluster_estimate([], seed=42, draws=0)


@pytest.mark.parametrize("defect", ["duplicate", "unknown", "reference", "targets", "status"])
def test_output_join_refuses_corruption(tmp_path, defect):
    dataset, _, rows = hear_fixture(tmp_path)
    source, _ = scorer.load_dataset(dataset, "hearincontext")
    if defect == "duplicate":
        rows.append(rows[0])
    elif defect == "unknown":
        rows[0]["id"] = "foreign"
    elif defect == "reference":
        rows[0]["reference"] = "mismatched"
    elif defect == "targets":
        rows[0]["target_terms"] = ["Erie"]
    else:
        rows[0]["status"] = "running"
    with pytest.raises(ValueError):
        scorer.join_output(source, rows, "hearincontext")


def test_source_must_be_balanced(tmp_path):
    dataset, _, _ = hear_fixture(tmp_path)
    for name in ("manifest.jsonl", "records.jsonl"):
        rows = scorer.read_jsonl(dataset / name)
        write_jsonl(dataset / name, rows[1:])
    with pytest.raises(ValueError, match="unpaired source parent"):
        scorer.load_dataset(dataset, "hearincontext")


def test_ami_uppercase_lexical_companion_strata_and_latency(tmp_path):
    dataset = tmp_path / "ami-technical-test"
    (dataset / "contexts").mkdir(parents=True)
    (dataset / "contexts" / "fixed.json").write_text(json.dumps({"terms": [
        {"text": "REMOTE"}, {"text": "REMOTE CONTROL"}]}), encoding="utf-8")
    manifest = [{"id": "ami1", "audio": "audio/1.wav", "text": "REMOTE CONTROL",
                 "target_terms": ["REMOTE", "REMOTE CONTROL"], "context_id": "fixed"}]
    write_jsonl(dataset / "manifest.jsonl", manifest)
    write_jsonl(dataset / "records.jsonl", [{"id": "ami1", "upstream": {
        "meeting_id": "m1", "speaker_id": "s1"}}])
    path = tmp_path / "ami-scripted.jsonl"
    rows = [{"id": "ami1", "reference": "REMOTE CONTROL", "hypothesis": "remote control",
             "target_terms": manifest[0]["target_terms"], "status": "ok",
             "error": None, "audio_duration_s": 1, "timings_ms": {},
             "metrics": scorer.score_text("REMOTE CONTROL", "remote control",
                                          manifest[0]["target_terms"]).to_dict(),
             "stage_latencies_ms": {"asr": 123}, "fresh_end_to_end_ms": 900,
             "cache_replay": True}]
    write_jsonl(path, rows)
    result = scorer.build_report(dataset, [path], benchmark="ami", scripted=True)
    summary = result["reports"][0]["summary"]
    assert summary["strict_written_term_acc"] == 0
    assert summary["lexical_term_acc_case_insensitive"] == summary["wer"] + 1 == 1
    assert summary["lexical_target_hits"] == 2  # Overlapping labels, not independent mentions.
    assert summary["stage_latencies_ms"]["asr"]["mean"] == 123
    assert summary["fresh_end_to_end_ms"]["count"] == 0
    assert result["dataset"]["fixed_vocabulary"] == ["REMOTE", "REMOTE CONTROL"]
    assert result["reports"][0]["strata"]["meeting"]["m1"]["wer"] == 0
    assert result["reports"][0]["strata"]["speaker"]["s1"]["attempted"] == 1


def test_baseline_report_adapter_and_wrong_dataset_rejected(tmp_path):
    dataset, _, rows = hear_fixture(tmp_path)
    log = tmp_path / "plain.jsonl"
    write_jsonl(log, rows)
    report = tmp_path / "baseline.json"
    report.write_text(json.dumps({"kind": "baseline_run", "status": "complete", "results": [
        {"dataset": dataset.name, "variant": "plain", "records": log.name, "summary": {"wer": .5}},
        {"dataset": "other", "variant": "plain", "records": "does-not-exist"}]}), encoding="utf-8")
    result = scorer.build_report(dataset, [report], benchmark="hearincontext", draws=20)
    assert result["reports"][0]["source"]["base_summary"] == {"wer": .5}
    assert result["reports"][0]["source"]["records_sha256"] == scorer.sha256(log)
    with pytest.raises(ValueError, match="no output records"):
        scorer.load_reports([report], tmp_path / "wrong")


def test_strict_json_rejects_duplicate_keys_and_nonfinite():
    with pytest.raises(ValueError, match="duplicate JSON"):
        scorer.strict_json('{"id": "first", "id": "second"}')
    with pytest.raises(ValueError, match="nonfinite"):
        scorer.strict_json('{"latency": NaN}')
    with pytest.raises(ValueError, match="nonfinite"):
        scorer.strict_json('{"latency": 1e999}')


def test_scripted_marker_requires_explicit_label(tmp_path):
    dataset, _, rows = hear_fixture(tmp_path)
    for row in rows:
        row["measurement"] = "SCRIPTED_TEST_ARTIFACT_NOT_ASR"
    path = tmp_path / "scripted-marked.jsonl"
    write_jsonl(path, rows)
    with pytest.raises(ValueError, match="requires --scripted"):
        scorer.build_report(dataset, [path], benchmark="hearincontext", draws=20)
    result = scorer.build_report(dataset, [path], benchmark="hearincontext", draws=20,
                                 scripted=True)
    assert result["measurement"] == "SCRIPTED_TEST_ARTIFACT_NOT_ASR"


@pytest.mark.parametrize("latency", [-1, True, "10", float("inf")])
def test_invalid_latency_is_not_reported_as_measurement(tmp_path, latency):
    dataset, _, rows = hear_fixture(tmp_path)
    rows[0]["stage_latencies_ms"]["asr"] = latency
    source, _ = scorer.load_dataset(dataset, "hearincontext")
    with pytest.raises((ValueError, TypeError), match="finite"):
        scorer.join_output(source, rows, "hearincontext")
