"""Offline review regressions. Xfails document unfixed cross-owner defects."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from contextvoice.data import public
from contextvoice.eval.manifest import ManifestError, load_manifest
from contextvoice.eval.metrics import score_text
from contextvoice.eval.runner import evaluate


def wav(amplitude=0.1):
    stream = io.BytesIO()
    sf.write(
        stream, amplitude * np.sin(np.arange(1600) * 0.1), 16000, format="WAV", subtype="PCM_16"
    )
    return stream.getvalue()


def hear(condition="C1", **overrides):
    return {
        "example_id": "case::" + condition,
        "context": "We are preparing a cake.",
        "reference_text": "Add flour.",
        "branch_word": "flour",
        "condition": condition,
        "speaker": "voice",
        "all_group_candidates": ["flour", "flower"],
        **overrides,
    }


@pytest.mark.parametrize("condition", ["C0", "C1", "U"])
def test_scoring_annotations_cannot_change_implicit_model_context(condition):
    _, original = public.hear_adapter(hear(condition))
    _, changed = public.hear_adapter(
        hear(
            condition,
            branch_word="SECRET_LABEL",
            reference_text="SECRET_REFERENCE",
            all_group_candidates=["SECRET_CANDIDATE"],
        )
    )
    assert original == changed
    assert "SECRET" not in json.dumps(changed)


@pytest.mark.parametrize("history", ["Use flourishes.", "Use FLOUR.", "Use flower."])
def test_explicit_targets_require_literal_supplied_history(history):
    row, ctx = public.hear_adapter(hear("C3", context=history))
    assert row["target_terms"] == []
    assert ctx["terms"] == []


def test_explicit_term_absent_reference_is_never_a_scoring_target():
    row, ctx = public.hear_adapter(hear("C3", context="Use flour.", reference_text="Add salt."))
    assert row["target_terms"] == []
    assert ctx["terms"][0]["text"] == "flour"  # Distractor permitted; target is not.


def test_uppercase_ami_term_accuracy_is_a_spelling_metric_not_wer():
    score = score_text(
        "USE THE REMOTE CONTROL",
        "use the remote control",
        ["REMOTE", "REMOTE CONTROL"],
        ["REMOTE", "REMOTE CONTROL"],
    )
    assert score.wer == 0
    assert score.target_hits == 0 and score.target_count == 2


def test_hear_c3_case_changes_remove_generic_targets_without_removing_history():
    row, ctx = public.hear_adapter(
        hear(
            "C3",
            branch_word="erie",
            reference_text="Describe the Erie setting.",
            context="The chapter follows Lake Erie.",
        )
    )
    assert row["target_terms"] == [] and ctx["terms"] == []
    assert ctx["snippets"] == ["The chapter follows Lake Erie."]


def test_strict_eval_rejects_duplicate_json_keys(tmp_path):
    (tmp_path / "manifest.jsonl").write_text(
        '{"id":"x","audio":"x.wav","text":"wrong","text":"right","target_terms":[]}',
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="duplicate JSON key"):
        load_manifest(tmp_path / "manifest.jsonl")


@pytest.mark.parametrize("reference,target", [("Use useStateful.", "useState"), ("USE LCD", "lcd")])
def test_strict_eval_rejects_targets_absent_at_exact_boundaries(tmp_path, reference, target):
    path = tmp_path / "manifest.jsonl"
    path.write_text(
        json.dumps({"id": "x", "audio": "x.wav", "text": reference, "target_terms": [target]}),
        encoding="utf-8",
    )
    with pytest.raises(ManifestError, match="absent"):
        load_manifest(path)


@pytest.mark.xfail(
    strict=True, reason="ContextASR joins by basename and silently overwrites colliding metadata"
)
def test_contextasr_rejects_ambiguous_source_audio_basename(tmp_path):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(
        metadata,
        [
            {
                "uniq_id": uid,
                "audio": directory + "/same.wav",
                "text": text,
                "domain_label": "Technology",
                "entity_list": [],
            }
            for uid, directory, text in [
                ("first", "one", "FIRST AUDIO"),
                ("second", "two", "SECOND AUDIO"),
            ]
        ],
    )
    archive = tmp_path / "input.tar"
    with tarfile.open(archive, "w") as tar:
        payload = wav()
        member = tarfile.TarInfo("one/same.wav")
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))
    # Rejecting collisions or resolving complete source paths are both safe.
    try:
        public.build_contextasr(tmp_path / "out", metadata, archive, limit=1)
    except ValueError:
        return
    result = load_manifest(tmp_path / "out/manifest.jsonl")
    assert result.utterances[0].text == "FIRST AUDIO"
    assert result.utterances[0].id == "contextasr-first"


@pytest.mark.xfail(
    strict=True, reason="HearInContext flattens distinct source paths to the same output WAV"
)
def test_hear_different_source_paths_cannot_overwrite_audio(tmp_path, monkeypatch):
    sources = {}
    for idx, amplitude in enumerate([0.1, 0.8]):
        path = tmp_path / f"source{idx}.wav"
        path.write_bytes(wav(amplitude))
        sources[f"audio/voice{idx}/same.wav"] = path

    def local_only(url, destination, **kwargs):
        return sources[next(key for key in sources if url.endswith(key))]

    monkeypatch.setattr(public, "download", local_only)
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(
        metadata,
        [
            hear(
                "C0",
                language="en",
                parent_id="parent",
                example_id=f"case{idx}::C0",
                audio=path,
                audio_sha256=public.file_hash(source),
                context="",
            )
            for idx, (path, source) in enumerate(sources.items())
        ],
    )
    try:
        public.build_hearincontext(
            tmp_path / "out", metadata, tmp_path / "cache", groups=1, workers=1
        )
    except ValueError:
        return  # Rejecting the collision is also valid.
    manifest = load_manifest(tmp_path / "out/manifest.jsonl")
    for row, source in zip(manifest, sources.values(), strict=True):
        expected, _ = sf.read(source)
        actual, _ = sf.read(row.audio_path)
        assert np.array_equal(actual, expected)


def test_eval_rejects_contextual_target_missing_from_context(tmp_path):
    public.write_json(tmp_path / "contexts/c.json", public.context(["distractor"]))
    row = public.manifest_row("x", "Call useState.", "c", ["useState"], "fixture", "voice")
    public.write_jsonl(tmp_path / "manifest.jsonl", [row])
    called = []

    def pipeline(audio, ctx):
        called.append(True)
        return "Call useState."

    report = evaluate(tmp_path / "manifest.jsonl", pipeline, audio_loader=lambda path: ([0.1], 0.1))
    assert report["summary"]["failed"] == 1
    assert not called


@pytest.mark.xfail(
    strict=True,
    reason="Public validator ignores duplicate JSON keys; strict eval loader rejects them",
)
def test_public_validator_rejects_duplicate_json_keys(tmp_path):
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio/x.wav").write_bytes(wav())
    public.write_json(tmp_path / "contexts/c.json", public.context())
    row = public.manifest_row("x", "reference", "c", [], "fixture", "voice")
    encoded = json.dumps(row).replace('"text": "reference"', '"text": "wrong", "text": "reference"')
    (tmp_path / "manifest.jsonl").write_text(encoded + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        public.validate(tmp_path)


def test_read_only_inventory_when_local_public_data_available():
    """Run manually via audit.py for complete source verification; this checks all rows."""
    spec = importlib.util.spec_from_file_location("review_data_audit", Path(__file__).with_name("audit.py"))
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    DATA, PUBLIC, inspect_dataset = audit.DATA, audit.PUBLIC, audit.inspect_dataset

    if not all((DATA / name / "manifest.jsonl").exists() for name in PUBLIC):
        pytest.skip("Local public data not installed; adversarial fixtures remain offline")
    expected = [(240, 240, 0), (160, 160, 201), (120, 120, 888), (320, 40, 66)]
    for name, (count, audio_count, targets) in zip(PUBLIC, expected, strict=True):
        result = inspect_dataset(DATA / name)
        assert (result["records"], result["unique_audio_paths"], result["targets"]) == (
            count,
            audio_count,
            targets,
        )
        assert result["issues"] == []
        assert result["provenance_manifest_matches"]
        assert result["sidecar_ids_match"]
        assert result["sidecar_duration_mismatches"] == 0


@pytest.mark.parametrize("second_path", ["two/same.wav", "two/SAME.wav"])
def test_contextasr_collision_preflight_never_converts_or_writes_audio(tmp_path, monkeypatch, second_path):
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [{
        "uniq_id": str(index), "audio": path, "text": "reference", "entity_list": [],
        "domain_label": "Technology" if index == 0 else "Other",
    } for index, path in enumerate(["one/same.wav", second_path])])
    writes = []
    monkeypatch.setattr(public, "convert_audio", lambda *a, **kw: writes.append(a))
    root = tmp_path / "new-output"
    with pytest.raises(ValueError, match="Duplicate"):
        public.build_contextasr(root, metadata, tmp_path / "must-not-open.tar", limit=1,
                                domains=["Technology"])
    assert writes == []
    assert not root.exists()
    assert not list(tmp_path.glob("*.building-*"))


@pytest.mark.parametrize("defect", ["slug", "casepath", "conflicting_hash"])
def test_hear_collision_preflight_never_downloads_or_converts(tmp_path, monkeypatch, defect):
    first = hear("C0", example_id="name?", audio="audio/one.wav", audio_sha256="a" * 64,
                 language="en", parent_id="parent")
    second = {**first, "example_id": "second", "audio": "audio/two.wav"}
    if defect == "slug":
        second["example_id"] = "name!"
    elif defect == "casepath":
        second["audio"] = "audio/ONE.wav"
    else:
        second.update(audio=first["audio"], audio_sha256="b" * 64)
    metadata = tmp_path / "metadata.jsonl"
    public.write_jsonl(metadata, [first, second])
    calls = []
    monkeypatch.setattr(public, "download", lambda *a, **kw: calls.append("download"))
    monkeypatch.setattr(public, "convert_audio", lambda *a, **kw: calls.append("convert"))
    with pytest.raises(ValueError):
        public.build_hearincontext(tmp_path / "out", metadata, tmp_path / "cache", groups=1)
    assert calls == []
    assert not (tmp_path / "out").exists()
    assert not list(tmp_path.glob("*.building-*"))
