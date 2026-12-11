import copy
import json
import tempfile
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from contextvoice.config_paths import default_data_root
from contextvoice.eval import (
    PipelineOutput,
    aggregate_reports,
    aggregate_results,
    evaluate,
    load_manifest,
)
from contextvoice.eval.__main__ import main


@pytest.fixture
def corpus():
    root = default_data_root() / "runs/eval-hardening/test-tmp"
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as folder:
        path = Path(folder)
        (path / "contexts").mkdir()
        (path / "contexts/ctx.json").write_text(
            '{"terms":[{"text":"useState"},{"text":"Redux"}]}', encoding="utf-8"
        )
        manifest = path / "manifest.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "id": "u1",
                    "audio": "audio.wav",
                    "text": "call useState",
                    "spoken": "call use state",
                    "target_terms": ["useState"],
                    "context_id": "ctx",
                }
            ),
            encoding="utf-8",
        )
        yield path, load_manifest(manifest)


def run(dataset, pipeline=lambda a, c: "call useState Redux", **kwargs):
    return evaluate(dataset, pipeline, audio_loader=lambda p: ([0], 0.25), **kwargs)


def test_file_request_is_frozen_and_cannot_copy_truth(corpus):
    _, dataset = corpus

    def inspect(request, ctx):
        assert request.id == "u1"
        assert request.audio_path.name == "audio.wav"
        for name in ("text", "reference", "spoken", "target_terms", "root", "context_path"):
            assert not hasattr(request, name)
        with pytest.raises(FrozenInstanceError):
            request.id = "altered"
        return "call useState"

    assert run(dataset, inspect, input_mode="utterance")["summary"]["wer"] == 0
    oracle = run(dataset, lambda request, ctx: request.text, input_mode="utterance")
    assert oracle["summary"]["succeeded"] == 0
    assert oracle["summary"]["failures_by_stage"] == {"pipeline": 1}


@pytest.mark.parametrize(
    "field,value",
    [
        ("target_hits", 999),
        ("target_hits", True),
        ("target_count", 2),
        ("word_errors", 0),
        ("reference_words", 3),
        ("wer", float("inf")),
        ("term_acc", True),
        ("term_fa", 0),
        ("false_terms", ["missing"]),
    ],
)
def test_forged_metrics_rejected_by_both_aggregation_apis(corpus, field, value):
    root, dataset = corpus
    report = run(dataset)
    report["utterances"][0]["metrics"][field] = value
    with pytest.raises(ValueError, match="u1"):
        aggregate_results(report["utterances"])
    path = root / "forged.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        aggregate_reports([path])
    output = root / "output"
    assert main(["aggregate", str(path), "--output-dir", str(output)]) == 2
    assert not output.exists()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(status="discarded"),
        lambda r: r.update(error={"stage": "pipeline"}),
        lambda r: r.update(status="error", metrics=None, error=None),
        lambda r: r.update(audio_duration_s=True),
        lambda r: r.update(target_terms=["useState", "useState"]),
        lambda r: r["timings_ms"].update(total=-1),
        lambda r: r["stage_latencies_ms"].update(asr=None),
        lambda r: r.update(hypothesis=None),
    ],
)
def test_malformed_rows_cannot_hide_as_exclusions(corpus, mutation):
    _, dataset = corpus
    row = run(dataset)["utterances"][0]
    mutation(row)
    with pytest.raises(ValueError, match="u1"):
        aggregate_results([row])


def test_snapshot_detects_omitted_false_alarm_and_legacy_shape_survives(corpus):
    _, dataset = corpus
    row = run(dataset)["utterances"][0]
    legacy = copy.deepcopy(row)
    del legacy["context_terms"]
    del legacy["targets_absent_from_context"]
    assert aggregate_results([legacy])["term_fa"] == 1
    row["metrics"].update(false_terms=[], term_fa=0)
    with pytest.raises(ValueError, match="recomputed"):
        aggregate_results([row])


def persist(root, report, name):
    path = root / name
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "key,value",
    [
        ("wer_normalization", "case_sensitive"),
        ("term_boundaries", "substring"),
        ("failure_policy", "ignore_errors"),
        ("benchmark_eligibility", "fixture"),
        ("reference_exposure", "exposed"),
        ("context_policy", "diagnostic"),
    ],
)
def test_incompatible_policies_are_rejected(corpus, key, value):
    root, dataset = corpus
    first, second = run(dataset), run(dataset)
    second["measurement"][key] = value
    with pytest.raises(ValueError, match="policy|policies"):
        aggregate_reports([persist(root, first, "a.json"), persist(root, second, "b.json")])


def test_provenance_retained_and_latency_split_by_cache_startup_and_config(corpus):
    root, dataset = corpus
    (root / "audio.wav").write_bytes(b"fixture-content-not-real-audio")
    declarations = {"pipeline_id": "scripted", "model": "none", "configuration": {"beam": 1}}
    first = run(dataset, provenance={**declarations, "cache_mode": "fresh", "startup_mode": "cold"})
    second = run(
        dataset, provenance={**declarations, "cache_mode": "cached", "startup_mode": "warm"}
    )
    third = run(dataset, provenance={**declarations, "configuration": {"beam": 2}})
    paths = [persist(root, r, f"{i}.json") for i, r in enumerate((first, second, third))]
    pooled = aggregate_reports(paths)
    assert len(pooled["summary"]["timing_groups"]) == 3
    assert pooled["sources"][0]["measurement"] == first["measurement"]
    assert pooled["sources"][0]["provenance"] == first["provenance"]
    assert pooled["measurement"]["wer_normalization"] == first["measurement"]["wer_normalization"]
    assert pooled["measurement"]["overlapping_rows"] == 2
    assert first["provenance"]["selected_ids"] == ["u1"]
    row = first["utterances"][0]
    assert len(row["audio_sha256"]) == len(row["context_sha256"]) == 64
    assert row["execution"]["execution_mode"] == "unknown"
    with pytest.raises(ValueError, match="overlapping"):
        aggregate_reports(paths, pooling_policy="disjoint_shards")
    copied = persist(root, first, "copy.json")
    with pytest.raises(ValueError, match="duplicate run_id"):
        aggregate_reports([paths[0], copied])


def test_per_row_execution_override_and_context_content_identity(corpus):
    root, dataset = corpus
    first = run(
        dataset,
        lambda a, c: PipelineOutput(
            "call useState", execution={"cache_mode": "cached", "startup_mode": "warm"}
        ),
    )
    assert first["utterances"][0]["execution"]["cache_mode"] == "cached"
    assert first["summary"]["timing_groups"][0]["classification"]["startup_mode"] == "warm"
    (root / "contexts/ctx.json").write_text('{"terms":[{"text":"useState"}]}', encoding="utf-8")
    second = run(dataset)
    assert first["manifest_sha256"] == second["manifest_sha256"]
    assert first["utterances"][0]["context_sha256"] != second["utterances"][0]["context_sha256"]
    bad = run(dataset, lambda a, c: PipelineOutput("", execution={"cache_mode": "pretend"}))
    assert bad["summary"]["failures_by_stage"] == {"output": 1}


def test_context_validation_has_explicit_control_escape_hatch(corpus):
    root, dataset = corpus
    (root / "contexts/ctx.json").write_text('{"terms":[]}', encoding="utf-8")
    calls = []
    normal = run(dataset, lambda a, c: calls.append(a) or "call useState")
    assert normal["summary"]["failed"] == 1
    assert calls == []
    assert normal["utterances"][0]["error"]["stage"] == "prepare"
    with pytest.raises(ValueError, match="experiment_label"):
        run(dataset, context_policy="diagnostic")
    control = run(dataset, context_policy="diagnostic", experiment_label="withheld-target-control")
    assert control["summary"]["succeeded"] == 1
    assert control["summary"]["targets_absent_from_context"] == 1
    assert control["utterances"][0]["context_condition"] == "withheld-target-control"
    manifest = dataset.manifest_path
    source = json.loads(manifest.read_text(encoding="utf-8"))
    source["context_id"] = None
    manifest.write_text(json.dumps(source), encoding="utf-8")
    no_context = run(load_manifest(manifest))
    assert no_context["utterances"][0]["context_condition"] == "no_context_control"
    assert run(load_manifest(manifest), context_policy="strict")["summary"]["failed"] == 1


def test_real_baseline_row_contract_and_cache_metadata_remain_compatible(corpus):
    from scripts import baselines_harness as harness

    root, dataset = corpus
    (root / "audio.wav").write_bytes(b"fake-audio")
    records, _ = harness.load_records(dataset.manifest_path)

    class Stages:
        def identity(self, stage):
            return {"fake": stage}

        def asr(self, audio, context):
            return harness.Transcript("call useState Redux")

    options = {"loader": lambda path: ([0], 0.25)}
    cache = harness.StageCache(root / "cache")
    first = harness.run_variant(records, "plain", harness.RunConfig(), Stages(), cache, **options)
    cached = harness.run_variant(records, "plain", harness.RunConfig(), Stages(), cache, **options)
    summary = harness.summarize(cached)
    assert aggregate_results(first)["term_fa"] == 1
    assert summary["succeeded"] == 1
    assert summary["fresh_end_to_end_ms"]["count"] == 0
    assert summary["cache_stages"]["asr"]["hits"] == 1
    assert summary["timings_ms"]["pipeline"]["count"] == 0
