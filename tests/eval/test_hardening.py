import copy
import json
import tempfile
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from contextvoice.eval import aggregate_reports, aggregate_results, evaluate, load_manifest
from contextvoice.eval.__main__ import main


@pytest.fixture
def corpus():
    root = Path("D:/contextvoice-data/runs/eval-hardening/test-tmp")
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
    assert aggregate_results([legacy])["term_fa"] == 1
    row["metrics"].update(false_terms=[], term_fa=0)
    with pytest.raises(ValueError, match="recomputed"):
        aggregate_results([row])
