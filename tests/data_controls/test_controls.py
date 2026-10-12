import json
from dataclasses import replace

import numpy as np
import pytest

from contextvoice.data.controls import add_noise, build_controls, validate_audio
from contextvoice.data.controls_corpus import (
    ABLATIONS,
    MANIFEST_FIELDS,
    VOICES,
    context_definitions,
    corpus_specs,
    validate_specs,
)
from contextvoice.data.controls_score import score_predictions
from contextvoice.data.controls_validate import validate_controls
from contextvoice.eval.manifest import load_context, load_manifest


class FakeSynth:
    def __init__(self):
        self.provenance = {"engine": "test-tone-not-speech"}
        self.calls = 0

    def synthesize(self, spec):
        self.calls += 1
        t = np.arange(2400) / 24000
        return (0.2 * np.sin(2 * np.pi * 240 * t)).astype(np.float32), 24000


def test_corpus_counts_clean_references_and_family_splits():
    specs = corpus_specs()
    assert len(specs) == 125
    assert sum(s.category == "negative" for s in specs) == 60
    assert sum(s.category == "near_homophone" for s in specs) == 40
    assert sum(s.category == "positive" for s in specs) == 25
    assert {s.voice for s in specs} == set(VOICES)
    assert len({s.text for s in specs}) == 125
    assert len({s.group_id for s in specs}) == 125
    for family in {s.family for s in specs}:
        assert len({s.split for s in specs if s.family == family}) == 1
    snippets = [t for c in context_definitions().values() for t in c["snippets"]]
    assert not any(s.text in snippet or s.spoken in snippet for s in specs for snippet in snippets)
    for word in ("cloud", "clause", "rich", "click", "use state", "provider"):
        assert any(word in s.text for s in specs if not s.target_terms)


@pytest.mark.parametrize(
    "mutation",
    [
        {"text": "Ask Claude."},
        {"target_terms": ("Claude",)},
        {"spoken": "A different sentence."},
    ],
)
def test_negative_contamination_rejected(mutation):
    with pytest.raises(ValueError):
        validate_specs([replace(corpus_specs()[0], **mutation)])


def test_noise_reproducibility_and_snr():
    t = np.arange(16000) / 16000
    clean = (0.1 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    noisy = add_noise(clean, "a")
    assert np.array_equal(noisy, add_noise(clean, "a"))
    assert not np.array_equal(noisy, add_noise(clean, "b"))
    snr = 20 * np.log10(np.sqrt(np.mean(clean**2)) / np.sqrt(np.mean((noisy - clean) ** 2)))
    assert snr == pytest.approx(18, abs=0.01)


def test_build_resume_strict_manifests_and_audio_hashes(tmp_path):
    root, run = tmp_path / "dataset", tmp_path / "run"
    synth = FakeSynth()
    first = build_controls(root, run_dir=run, limit=3, synthesizer=synth)
    assert first["completed_clips"] == 3
    assert first["status"] == "partial"
    assert synth.calls == 2
    metadata = [json.loads(x) for x in (root / "metadata.jsonl").read_text().splitlines()]
    hashes = {r["id"]: r["audio_sha256"] for r in metadata}
    second = build_controls(root, run_dir=run, limit=8, synthesizer=synth)
    assert second["completed_clips"] == 8
    assert synth.calls == 4  # Previously generated clean audio supplies its noisy pair.
    manifests = [load_manifest(root / f"manifest.{a}.jsonl") for a in ABLATIONS]
    assert all(len(m) == 8 for m in manifests)
    for i in range(8):
        assert len({m.utterances[i].id for m in manifests}) == 1
        assert len({m.utterances[i].audio for m in manifests}) == 1
        assert len({m.utterances[i].split for m in manifests}) == 1
    for ablation in ABLATIONS:
        load_context(root / "contexts" / f"{ablation}.json")
    for line in (root / "manifest.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row.keys() == MANIFEST_FIELDS
        assert row["target_terms"] == []
        info = validate_audio(root / row["audio"])
        if row["id"] in hashes:
            assert info["audio_sha256"] == hashes[row["id"]]
    assert "Completed: 8/250" in (run / "progress.md").read_text()


def test_full_fake_build_and_pair_scoring(tmp_path):
    root = tmp_path / "dataset"
    summary = build_controls(root, run_dir=tmp_path / "run", synthesizer=FakeSynth())
    assert summary["status"] == "complete"
    assert summary["completed_clips"] == 250
    assert summary["clean_negatives"] == 100
    validation = validate_controls(root)
    assert validation["validated_paired_rows"] == 1000
    assert validation["template_families"] == 20
    rows = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
    predictions = []
    for r in rows:
        for a in ABLATIONS:
            # Empty context may hallucinate too; fixed inventory must detect this.
            hypothesis = r["text"] + (" Claude" if not r["target_terms"] else "")
            if not r["target_terms"] and a == "homophones":
                hypothesis += " Rich"
            predictions.append({"id": r["id"], "ablation": a, "hypothesis": hypothesis})
    path = tmp_path / "predictions.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in predictions))
    report = score_predictions(root, path)
    assert len(report["utterances"]) == 1000
    assert report["summary"]["none"]["negative_fa_per_clip"] == 1
    assert report["summary"]["homophones"]["negative_fa_per_clip"] == 2
    assert report["summary"]["project"]["term_acc"] == 1
    assert report["paired_deltas"]["homophones"]["mean_fa_delta_vs_none"] == 1
    assert report["paired_deltas"]["homophones"]["distinct_utterance_groups"] == 100
    clean_report = score_predictions(root, path, condition="clean", split="test")
    assert clean_report["summary"]["none"]["negative_clips"] == 54
    assert clean_report["summary"]["none"]["target_count"] == 15
    assert len(clean_report["utterances"]) == 69 * 4
    path.write_text(json.dumps(predictions[0]) + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        score_predictions(root, path)
    path.write_text((json.dumps(predictions[0]) + "\n") * 2)
    with pytest.raises(ValueError, match="duplicate"):
        score_predictions(root, path)
    paired_path = root / "manifest.none.jsonl"
    paired_rows = paired_path.read_text().splitlines()
    paired_row = json.loads(paired_rows[0])
    paired_row["text"] = "This reference has been replaced."
    paired_rows[0] = json.dumps(paired_row)
    paired_path.write_text("\n".join(paired_rows) + "\n")
    with pytest.raises(ValueError, match="differs from corpus"):
        validate_controls(root)


def test_changed_definitions_or_audio_fail_resume(tmp_path):
    root = tmp_path / "dataset"
    build_controls(root, run_dir=tmp_path / "run", limit=2, synthesizer=FakeSynth())
    metadata = json.loads((root / "metadata.jsonl").read_text().splitlines()[0])
    meta_lines = (root / "metadata.jsonl").read_text().splitlines()
    metadata["audio_sha256"] = "0" * 64
    meta_lines[0] = json.dumps(metadata)
    (root / "metadata.jsonl").write_text("\n".join(meta_lines) + "\n")
    with pytest.raises(ValueError, match="hash changed"):
        build_controls(root, run_dir=tmp_path / "run", limit=2, synthesizer=FakeSynth())
    provenance = json.loads((root / "provenance.json").read_text())
    provenance["definition_sha256"] = "changed"
    (root / "provenance.json").write_text(json.dumps(provenance))
    with pytest.raises(ValueError, match="definitions changed"):
        build_controls(root, run_dir=tmp_path / "run", synthesizer=FakeSynth())
