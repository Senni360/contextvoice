"""Offline adapter, reference-integrity and real-audio conversion tests."""

import io
import json
import tarfile

import numpy as np
import pytest
import soundfile as sf

from contextvoice.data.public import (
    build_ami,
    build_contextasr,
    build_librispeech,
    contains_term,
    context,
    convert_audio,
    hear_adapter,
    manifest_row,
    safe_relative,
    validate,
    write_json,
    write_jsonl,
)


def audio_bytes(rate=16000, channels=1, format="WAV"):
    buf = io.BytesIO()
    signal = np.sin(np.arange(rate) * 0.05).astype(np.float32) * 0.1
    if channels == 2:
        signal = np.column_stack([signal, signal])
    sf.write(buf, signal, rate, format=format, subtype="PCM_16")
    return buf.getvalue()


def tar_member(tar, name, payload):
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    tar.addfile(member, io.BytesIO(payload))


@pytest.mark.parametrize(
    "path", ["../bad.wav", "/root.wav", "C:/x.wav", "audio/../../bad.wav", "\\\\host\\share"]
)
def test_reject_unsafe_paths(path):
    with pytest.raises(ValueError):
        safe_relative(path)


def test_term_boundaries_and_case():
    assert contains_term("Use LCD, then a chip.", "LCD")
    assert not contains_term("lcd chips", "LCD")
    assert not contains_term("lcd chips", "chip")


def test_conversion_preserves_duration_and_signal(tmp_path):
    destination = tmp_path / "converted.wav"
    duration = convert_audio(io.BytesIO(audio_bytes(48000, 2)), destination)
    data, rate = sf.read(destination)
    assert rate == 16000 and data.ndim == 1 and len(data) == 16000
    assert duration == 1.0 and np.max(np.abs(data)) > 0.09


@pytest.mark.parametrize("condition", ["C0", "C1", "U"])
def test_implicit_context_never_leaks_scoring_annotations(condition):
    upstream = {
        "example_id": "a::" + condition,
        "context": "A bakery order.",
        "branch_word": "flour",
        "all_group_candidates": ["flower", "flour"],
        "condition": condition,
        "reference_text": "Add flour.",
        "speaker": "s",
    }
    row, ctx = hear_adapter(upstream)
    assert ctx["terms"] == [] and row["target_terms"] == []
    assert ctx["snippets"] == ["A bakery order."]
    assert "flour" not in json.dumps(ctx) and "flower" not in json.dumps(ctx)


def test_explicit_context_uses_only_supplied_target():
    row, ctx = hear_adapter(
        {
            "example_id": "a::C3",
            "context": "The ingredient is flour.",
            "branch_word": "flour",
            "condition": "C3",
            "reference_text": "Add flour.",
            "speaker": "s",
        }
    )
    assert row["target_terms"] == ["flour"]
    assert ctx["terms"][0]["text"] == "flour"


def test_librispeech_balances_speakers_and_preserves_reference(tmp_path):
    archive = tmp_path / "libri.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for speaker in ["1", "2"]:
            directory = f"LibriSpeech/test-clean/{speaker}/10"
            tar_member(
                tar,
                directory + f"/{speaker}-10.trans.txt",
                f"{speaker}-10-0001 EXACT UPSTREAM TEXT\n{speaker}-10-0002 SECOND\n".encode(),
            )
            for idx in ["0001", "0002"]:
                tar_member(tar, f"{directory}/{speaker}-10-{idx}.flac", audio_bytes(format="FLAC"))
    root = tmp_path / "out"
    result = build_librispeech(root, archive, limit=2)
    rows = [json.loads(x) for x in (root / "manifest.jsonl").read_text().splitlines()]
    assert {r["speaker"] for r in rows} == {"1", "2"}
    assert all(r["text"] == "EXACT UPSTREAM TEXT" and r["spoken"] == "" for r in rows)
    assert result["clips"] == 2 and validate(root)["clips"] == 2


def test_contextasr_preserves_supplied_bias_list_filters_absent_targets(tmp_path):
    upstream = {
        "uniq_id": "original",
        "audio": "audio/original.wav",
        "text": "Use Kubernetes.",
        "domain_label": "technology",
        "entity_list": ["Kubernetes", "absent"],
    }
    metadata = tmp_path / "metadata.jsonl"
    write_jsonl(metadata, [upstream])
    archive = tmp_path / "audio.tar"
    with tarfile.open(archive, "w") as tar:
        tar_member(tar, "../../original.wav", audio_bytes())
    root = tmp_path / "out"
    build_contextasr(root, metadata, archive, limit=1)
    row = json.loads((root / "manifest.jsonl").read_text())
    assert row["text"] == upstream["text"] and row["target_terms"] == ["Kubernetes"]
    ctx = json.loads((root / "contexts/contextasr-original.json").read_text())
    assert [t["text"] for t in ctx["terms"]] == ["Kubernetes", "absent"]
    assert not (tmp_path / "original.wav").exists()


def test_validator_rejects_extra_keys_and_targets_outside_context(tmp_path):
    convert_audio(io.BytesIO(audio_bytes()), tmp_path / "audio/x.wav")
    write_json(tmp_path / "contexts/c.json", context(["chip"]))
    row = manifest_row("x", "Use chip.", "c", ["chip"], "fixture", "s")
    write_jsonl(tmp_path / "manifest.jsonl", [row])
    assert validate(tmp_path)["clips"] == 1
    row["extra"] = "forbidden"
    write_jsonl(tmp_path / "manifest.jsonl", [row])
    with pytest.raises(ValueError, match="keys"):
        validate(tmp_path)
    row.pop("extra")
    row["target_terms"] = ["absent"]
    write_jsonl(tmp_path / "manifest.jsonl", [row])
    with pytest.raises(ValueError, match="Targets"):
        validate(tmp_path)


def test_ami_preserves_uppercase_reference_and_real_source_id(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    payload = audio_bytes()  # Extend to 3s so it passes the useful duration filter.
    data, rate = sf.read(io.BytesIO(payload))
    buf = io.BytesIO()
    sf.write(buf, np.tile(data, 3), rate, format="WAV", subtype="PCM_16")
    upstream = {
        "audio_id": "AMI_MEETING_SPEAKER_1",
        "meeting_id": "meeting",
        "text": "USE THE REMOTE CONTROL AND LCD",
        "speaker_id": "speaker",
        "audio": {"bytes": buf.getvalue(), "path": "original.wav"},
    }
    parquet = tmp_path / "ami.parquet"
    pq.write_table(pa.Table.from_pylist([upstream]), parquet)
    root = tmp_path / "out"
    result = build_ami(root, parquet, limit=1)
    row = json.loads((root / "manifest.jsonl").read_text())
    assert row["text"] == upstream["text"] and row["speaker"] == "speaker"
    assert row["id"] == "ami-AMI_MEETING_SPEAKER_1"
    assert "REMOTE CONTROL" in row["target_terms"] and "LCD" in row["target_terms"]
    assert result["clips"] == 1


def test_context_deserializes_into_shared_contract():
    from contextvoice.types import ContextBundle, Term

    value = context(["Kubernetes"], summary="Software project", snippets=["provided history"])
    bundle = ContextBundle(
        terms=[Term(**t) for t in value["terms"]],
        summary=value["summary"],
        snippets=value["snippets"],
    )
    assert bundle.top_terms(1)[0].text == "Kubernetes"
    assert bundle.snippets == ["provided history"]


def test_validator_rejects_duplicate_ids(tmp_path):
    convert_audio(io.BytesIO(audio_bytes()), tmp_path / "audio/x.wav")
    write_json(tmp_path / "contexts/c.json", context())
    row = manifest_row("x", "reference", "c", [], "fixture", "speaker")
    write_jsonl(tmp_path / "manifest.jsonl", [row, row])
    with pytest.raises(ValueError, match="Duplicate"):
        validate(tmp_path)


def test_validator_rejects_stereo_source_wav(tmp_path):
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio/x.wav").write_bytes(audio_bytes(channels=2))
    write_json(tmp_path / "contexts/c.json", context())
    write_jsonl(
        tmp_path / "manifest.jsonl", [manifest_row("x", "reference", "c", [], "fixture", "speaker")]
    )
    with pytest.raises(ValueError, match="mono"):
        validate(tmp_path)
