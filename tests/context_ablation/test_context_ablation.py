"""Offline contracts for scoring-only targets and immutable context substitutions."""

import importlib.util
import json
from pathlib import Path

import pytest

from contextvoice.types import ContextBundle, Term

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/context_ablation.py"
spec = importlib.util.spec_from_file_location("context_ablation", SCRIPT)
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def freeze(root):
    ablation.write_json(
        root / "fingerprints.json",
        {
            "files": {
                p.relative_to(root).as_posix(): ablation.sha(p)
                for p in root.rglob("*")
                if p.is_file() and p.name != "fingerprints.json"
            }
        },
    )


def fixture(tmp_path):
    source, snapshot = tmp_path / "original", tmp_path / "snapshot"
    source.mkdir()
    snapshot.mkdir()
    row = {
        "id": "one",
        "audio": "audio/one.wav",
        "text": "rename MissingAPI",
        "spoken": "rename missing a p i",
        "target_terms": ["MissingAPI"],
        "context_id": "repo-mini",
        "split": "test",
        "source": "synth-kokoro",
    }
    (source / "manifest.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (source / "audio").mkdir()
    (source / "audio/one.wav").write_bytes(b"immutable audio fixture")
    ablation.write_json(source / "contexts/repo-mini.json", {"terms": [{"text": "MissingAPI"}]})
    freeze(source)
    ablation.write_json(
        snapshot / "contexts/repo-mini.json",
        {"terms": [{"text": "ActualAPI", "weight": 2}], "summary": "independent repo"},
    )
    ablation.write_json(
        snapshot / "snapshot.json",
        {
            "source_manifest_sha256": ablation.sha(source / "manifest.jsonl"),
            "source_fingerprints_sha256": ablation.sha(source / "fingerprints.json"),
            "implementation_hashes": {},
            "collector_options": {},
            "repos": [],
            "holdout_policy": {},
            "pilot_manifest_sha256": "pilot",
        },
    )
    freeze(snapshot)
    return source, snapshot


def test_coverage_is_exact_and_counts_occurrences_without_mutation():
    ctx = ContextBundle(
        [Term(f"Noise{i}", weight=100 - i) for i in range(16)] + [Term("RealAPI", weight=1)]
    )
    rows = [
        {"context_id": "repo", "target_terms": ["RealAPI", "realAPI"]},
        {"context_id": "repo", "target_terms": ["RealAPI"]},
    ]
    before = ablation.to_dict(ctx)
    score = ablation.coverage(rows, {"repo": ctx})
    assert score["full"]["covered_occurrences"] == 2
    assert score["top16"]["covered_occurrences"] == 0
    assert score["top64"]["complete_utterances"] == 1
    assert ablation.to_dict(ctx) == before


def test_overlap_matches_baseline_normalization_and_cross_reference():
    rows = [
        {"id": "overlap", "split": "test", "text": "unseen", "spoken": " USE—State! "},
        {"id": "held", "split": "test", "text": "independent"},
        {"id": "dev", "split": "dev", "text": "independent"},
    ]
    policy = ablation.holdout_policy(rows, [{"text": "ｕｓｅ State", "split": "dev"}])
    assert policy["selected_ids"] == ["held"]
    assert policy["excluded_overlap_ids"] == ["overlap"]


@pytest.mark.parametrize("fallback", [False, True])
def test_view_preserves_manifest_audio_and_independent_context(tmp_path, monkeypatch, fallback):
    source, snapshot = fixture(tmp_path)
    if fallback:

        def fail(*args):
            raise OSError("hardlink unavailable")

        monkeypatch.setattr(ablation.os, "link", fail)
    original_freeze = ablation.sha(source / "fingerprints.json")
    output = tmp_path / "view"
    result = ablation.build_view(source, snapshot, output)
    assert result["audio_materialization"]["copy" if fallback else "hardlink"] == 1
    assert (output / "manifest.jsonl").read_bytes() == (source / "manifest.jsonl").read_bytes()
    assert (output / "audio/one.wav").read_bytes() == (source / "audio/one.wav").read_bytes()
    assert (output / "contexts/repo-mini.json").read_bytes() == (
        snapshot / "contexts/repo-mini.json"
    ).read_bytes()
    assert "MissingAPI" not in (output / "contexts/repo-mini.json").read_text()
    assert (
        json.loads((output / "experiment-policy.json").read_text())["context_policy"]
        == "diagnostic"
    )
    assert ablation.sha(source / "fingerprints.json") == original_freeze
    ablation.verify_fingerprints(source)
    ablation.verify_fingerprints(output)
    with pytest.raises(FileExistsError):
        ablation.build_view(source, snapshot, output)
    (output / "contexts/repo-mini.json").write_text("changed")
    with pytest.raises(ValueError, match="fingerprint changed"):
        ablation.verify_fingerprints(output)


def test_snapshot_source_mismatch_and_unsafe_fingerprints_are_rejected(tmp_path):
    source, snapshot = fixture(tmp_path)
    data = json.loads((snapshot / "snapshot.json").read_text())
    data["source_manifest_sha256"] = "wrong"
    ablation.write_json(snapshot / "snapshot.json", data)
    freeze(snapshot)
    with pytest.raises(ValueError, match="manifest mismatch"):
        ablation.build_view(source, snapshot, tmp_path / "view")
    ablation.write_json(snapshot / "fingerprints.json", {"files": {"../outside": "x"}})
    with pytest.raises(ValueError, match="traversal"):
        ablation.verify_fingerprints(snapshot)


def test_diagnostic_eval_keeps_missing_targets(tmp_path):
    import numpy as np

    from contextvoice.eval.runner import evaluate
    from contextvoice.types import Transcript

    source, snapshot = fixture(tmp_path)
    output = tmp_path / "view"
    ablation.build_view(source, snapshot, output)
    calls = []

    def pipeline(audio, ctx):
        calls.append([t.text for t in ctx.terms])
        return Transcript(text="rename MissingAPI")

    result = evaluate(
        output / "manifest.jsonl",
        pipeline,
        context_policy="diagnostic",
        experiment_label="production_context_ablation",
        audio_loader=lambda p: (np.zeros(16000, dtype=np.float32), 1.0),
    )
    assert calls == [["ActualAPI"]]
    assert result["utterances"][0]["status"] == "ok"
    assert result["utterances"][0]["targets_absent_from_context"] == ["MissingAPI"]


def test_character_prefilter_records_whole_term_limits_only():
    ctx = ContextBundle([Term(f"LongIdentifier{i:02d}" + "x" * 60) for i in range(64)])
    transported = ablation.character_prefilter({"repo": ctx})["repo"]
    assert transported["top16"]["character_limited"] is False
    assert transported["top64"]["character_limited"] is True
    assert transported["top64"]["hotword_chars"] <= 1500
    assert len(transported["top64"]["retained_terms"]) < 64
    assert "fully_transported_terms" not in transported["top64"]
