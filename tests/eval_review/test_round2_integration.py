"""Independent row-contract integration and honest unresolved companion findings."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

from contextvoice.config_paths import default_data_root
from contextvoice.eval import PipelineOutput, aggregate_results, evaluate


def module(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    )
    result = importlib.util.module_from_spec(spec)
    # Baseline dataclasses require their module registered during execution.
    import sys

    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def test_complete_snapshot_rejects_missing_fa_legacy_is_honestly_unverified(
    dataset_factory, silent_loader
):
    report = evaluate(dataset_factory(), lambda a, c: "Redux", audio_loader=silent_loader)
    rows = copy.deepcopy(report["utterances"])
    for row in rows:
        row["metrics"].update(term_fa=0, false_terms=[])
    with pytest.raises(ValueError, match="recomputed"):
        aggregate_results(rows)
    for row in rows:
        del row["context_terms"]
        del row["targets_absent_from_context"]
    result = aggregate_results(rows)
    assert result["term_fa"] == 0
    assert result["metric_validation_counts"] == {
        "reference_hypothesis_only_FA_completeness_unverified": 3
    }


def test_reported_stages_and_execution_overrides_keep_distinct_timing_groups(
    dataset_factory, silent_loader
):
    states = iter(["fresh", "cached", "fresh"])
    report = evaluate(
        dataset_factory(),
        lambda a, c: PipelineOutput("Redux", {"asr": 5}, {"cache_mode": next(states)}),
        audio_loader=silent_loader,
        provenance={"pipeline_id": "test-only", "execution_mode": "scripted",
                    "benchmark_eligibility": "fixture", "startup_mode": "warm"},
    )
    groups = report["summary"]["timing_groups"]
    assert {g["classification"]["cache_mode"]: g["attempted"] for g in groups} == {
        "fresh": 2, "cached": 1
    }
    assert all(g["classification"]["execution_mode"] == "scripted" for g in groups)
    assert report["summary"]["stage_latencies_ms"]["asr"]["source"] == "pipeline_reported"


def test_baseline_fresh_cache_and_failure_rows_obey_complete_and_legacy_contracts(
    review_root, dataset_factory, silent_loader
):
    harness = module("baselines_harness")
    dataset = dataset_factory()
    # Distinct content identities avoid deliberate cross-ID cache reuse on silence.
    for index, utterance in enumerate(dataset):
        utterance.audio_path.write_bytes(utterance.audio_path.read_bytes() + bytes([index]))
    records, _ = harness.load_records(dataset.manifest_path)

    class Stages:
        calls = 0

        def identity(self, stage):
            return {"review_fixture": stage}

        def asr(self, audio, context):
            self.calls += 1
            return harness.Transcript("Redux", latency_ms=999999)

    stages = Stages()
    cache = harness.StageCache(review_root / "baseline-cache")
    options = {"loader": silent_loader}
    fresh = harness.run_variant(records, "plain", harness.RunConfig(), stages, cache, **options)
    calls = stages.calls
    cached = harness.run_variant(records, "plain", harness.RunConfig(), stages, cache, **options)
    assert stages.calls == calls > 0
    fresh_summary, cached_summary = harness.summarize(fresh), harness.summarize(cached)
    assert fresh_summary["succeeded"] == cached_summary["succeeded"] == 3
    assert fresh_summary["term_fa"] == cached_summary["term_fa"] == 1
    assert fresh_summary["fresh_end_to_end_ms"]["count"] == 3
    assert cached_summary["fresh_end_to_end_ms"]["count"] == 0
    assert cached_summary["cache_stages"]["asr"]["hits"] == 3
    assert cached_summary["timings_ms"]["pipeline"]["count"] == 0
    assert cached_summary["stage_latencies_ms"] == {}
    assert cached_summary["metric_validation_counts"] == {
        "reference_hypothesis_context": 3
    }
    # New producers include the complete context inventory. Preserve the older
    # guarantee separately: a legacy row cannot claim completeness without it.
    legacy = copy.deepcopy(cached)
    for row in legacy:
        del row["context_terms"]
        del row["targets_absent_from_context"]
    assert harness.summarize(legacy)["metric_validation_counts"] == {
        "reference_hypothesis_only_FA_completeness_unverified": 3
    }

    class Broken(Stages):
        def asr(self, audio, context):
            raise RuntimeError("review-only failure")

    failed = harness.run_variant(
        records, "plain", harness.RunConfig(), Broken(),
        harness.StageCache(review_root / "unused", mode="off"), **options
    )
    summary = harness.summarize(failed)
    assert summary["failed"] == 3
    assert summary["failures_by_stage"] == {"asr": 3}
    assert summary["wer"] is summary["term_acc"] is None


def companion_fixture(review_root, dataset_factory, manifest_rows, silent_loader):
    dataset = dataset_factory([manifest_rows[0]])
    (review_root / "records.jsonl").write_text(json.dumps({
        "id": manifest_rows[0]["id"], "upstream": {"meeting_id": "fixture", "speaker_id": "fixture"}
    }) + "\n", encoding="utf-8")
    report = evaluate(
        dataset, lambda a, c: "rename useState in AuthProvider.tsx", audio_loader=silent_loader,
        provenance={"execution_mode": "scripted", "benchmark_eligibility": "fixture"}
    )
    path = review_root / "scripted-evaluation.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return module("benchmark_pairs_run"), path, report


def test_companion_explicit_scripted_run_has_correct_lexical_score(
    review_root, dataset_factory, manifest_rows, silent_loader
):
    scorer, path, _ = companion_fixture(review_root, dataset_factory, manifest_rows, silent_loader)
    result = scorer.build_report(review_root, [path], benchmark="ami", scripted=True, draws=10)
    assert result["measurement"] == "SCRIPTED_TEST_ARTIFACT_NOT_ASR"
    assert result["reports"][0]["summary"]["lexical_term_acc_case_insensitive"] == 1


def test_companion_actual_source_inventory_retains_groups_and_case_policy():
    scorer = module("benchmark_pairs_run")
    root = default_data_root() / "datasets"
    if not (root / "hearincontext-english/manifest.jsonl").exists():
        pytest.skip("Public data absent; source-inventory check needs local artifacts")
    hear, info = scorer.load_dataset(root / "hearincontext-english", "hearincontext")
    assert (info["records"], info["unique_audio"], info["parent_groups"]) == (320, 40, 20)
    assert sum(bool(row["targets"]) for row in hear.values()) == 66
    assert sum(row["condition"] == "C3" for row in hear.values()) == 80
    assert all(scorer.lexical_contains(row["reference"], row["branch"]) for row in hear.values())
    ami, info = scorer.load_dataset(root / "ami-technical-test", "ami")
    assert (info["records"], info["unique_audio"]) == (160, 160)
    assert sum(len(row["targets"]) for row in ami.values()) == 201
    assert len(info["fixed_vocabulary"]) == 22
    assert all(term == term.upper() for term in info["fixed_vocabulary"])


def test_companion_requires_scripted_opt_in_for_hardened_fixture_report(
    review_root, dataset_factory, manifest_rows, silent_loader
):
    scorer, path, _ = companion_fixture(review_root, dataset_factory, manifest_rows, silent_loader)
    with pytest.raises(ValueError, match="scripted|fixture"):
        scorer.build_report(review_root, [path], benchmark="ami", draws=10)


def test_companion_rejects_unstructured_scored_failure(
    review_root, dataset_factory, manifest_rows, silent_loader
):
    scorer, path, report = companion_fixture(review_root, dataset_factory, manifest_rows, silent_loader)
    row = report["utterances"][0]
    row.update(status="error", error=None)  # Leaves success hypothesis and scored metrics behind.
    with pytest.raises(ValueError):
        aggregate_results([row])
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        scorer.build_report(review_root, [path], benchmark="ami", scripted=True, draws=10)
