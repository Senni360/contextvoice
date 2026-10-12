"""Exercise retrospective updates on tiny local sources, never delivered artifacts."""

import importlib.util
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from contextvoice.data import public

SPEC = importlib.util.spec_from_file_location(
    "data_public_provenance",
    Path(__file__).resolve().parents[2] / "scripts/data_public_provenance.py",
)
retro = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(retro)


def add_member(tar, name, payload):
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    tar.addfile(member, io.BytesIO(payload))


def make_sources(tmp_path, monkeypatch):
    cache = tmp_path / "_public_sources"
    cache.mkdir()
    buf = io.BytesIO()
    sf.write(buf, 0.1 * np.sin(np.arange(48000) * 0.1), 16000, format="WAV", subtype="PCM_16")
    payload = buf.getvalue()
    libri = cache / "librispeech-test-clean.tar.gz"
    with tarfile.open(libri, "w:gz") as tar:
        add_member(tar, "LibriSpeech/test-clean/1/2/1-2.trans.txt", b"1-2-3 UPSTREAM REFERENCE\n")
        add_member(tar, "LibriSpeech/test-clean/1/2/1-2-3.flac", payload)
    public.build_librispeech(tmp_path / retro.NAMES[0], libri, limit=1)
    ami = cache / "ami-ihm-test-0.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "audio_id": "meeting",
                    "text": "USE THE LCD",
                    "speaker_id": "speaker",
                    "audio": {"bytes": payload, "path": "source.wav"},
                }
            ]
        ),
        ami,
    )
    public.build_ami(tmp_path / retro.NAMES[1], ami, limit=1)
    metadata = cache / "contextasr-english.jsonl"
    public.write_jsonl(
        metadata,
        [
            {
                "uniq_id": "BANK-1",
                "audio": "audio/BANK-1.wav",
                "text": "Use Kubernetes.",
                "domain_label": "Technology",
                "entity_list": ["Kubernetes"],
            }
        ],
    )
    context_archive = cache / "context.tar"
    with tarfile.open(context_archive, "w") as tar:
        add_member(tar, "./BANK-1.wav", payload)
    public.build_contextasr(tmp_path / retro.NAMES[2], metadata, context_archive, limit=1)
    context_archive.unlink()  # No ContextASR source audio is available to the retrospective update.
    path = "audio/voice/source.wav"
    source = cache / "hearincontext-audio" / path
    source.parent.mkdir(parents=True)
    source.write_bytes(payload)
    metadata = cache / "hearincontext-test.jsonl"
    public.write_jsonl(
        metadata,
        [
            {
                "example_id": "case-C0",
                "audio": path,
                "audio_sha256": public.file_hash(source),
                "parent_id": "parent",
                "language": "en",
                "condition": "C0",
                "context": "",
                "branch_word": "flour",
                "reference_text": "Add flour.",
                "speaker": "voice",
            }
        ],
    )
    monkeypatch.setattr(public, "download", lambda *args, **kwargs: source)
    public.build_hearincontext(
        tmp_path / retro.NAMES[3], metadata, cache / "hearincontext-audio", groups=1, workers=1
    )
    # Simulate the original artifacts lacking conversion/hash instrumentation.
    for name in retro.NAMES:
        root = tmp_path / name
        records = list(public.read_jsonl(root / "records.jsonl"))
        for record in records:
            for key in (
                "conversion_runtime",
                "conversion_seconds",
                "output_audio_sha256",
                "source_audio_sha256",
            ):
                record.pop(key)
        public.write_jsonl(root / "records.jsonl", records)
        provenance = public.strict_json((root / "provenance.json").read_text())
        provenance.pop("records_sha256")
        public.write_json(root / "provenance.json", provenance)
    return tmp_path


def sidecars(data):
    return {
        str(data / name / file): public.file_hash(data / name / file)
        for name in retro.NAMES
        for file in ("records.jsonl", "provenance.json")
    }


def test_retrospective_dry_run_apply_and_backup_preserve_artifacts(tmp_path, monkeypatch):
    data = make_sources(tmp_path, monkeypatch)
    reports = tmp_path / "reports"
    originals = sidecars(data)
    snapshots = {name: retro.snapshot(data / name) for name in retro.NAMES}
    report = retro.update(data, reports)
    assert sidecars(data) == originals
    assert [r["source_pcm_verified"] for r in report["datasets"].values()] == [1, 1, 0, 1]
    report = retro.update(data, reports, apply=True)
    for name in retro.NAMES:
        root = data / name
        assert retro.snapshot(root) == snapshots[name]
        for filename in ("records.jsonl", "provenance.json"):
            assert (
                public.file_hash(Path(report["backup"]) / name / filename)
                == originals[str(root / filename)]
            )
        record = next(public.read_jsonl(root / "records.jsonl"))
        provenance = json.loads((root / "provenance.json").read_text())
        assert record["conversion_runtime"] is None and record["conversion_seconds"] is None
        assert provenance["records_sha256"] == public.file_hash(root / "records.jsonl")
        assert record["output_audio_sha256"] in snapshots[name].values()
        assert (record["source_audio_sha256"] is None) == name.startswith("contextasr")
    context = public.strict_json((data / retro.NAMES[2] / "provenance.json").read_text())
    assert context["observed_id_families"] == {"BANK": 1}
    assert context["archive_sha256"]  # Preserve the previously known full archive hash.


@pytest.mark.parametrize("tamper", ["source_audio", "source_metadata", "output_audio"])
def test_failed_retrospective_verification_never_updates_sidecars(tmp_path, monkeypatch, tamper):
    data = make_sources(tmp_path, monkeypatch)
    if tamper == "source_audio":
        path = data / "_public_sources/hearincontext-audio/audio/voice/source.wav"
        path.write_bytes(b"corrupt")
    elif tamper == "source_metadata":
        path = data / "_public_sources/contextasr-english.jsonl"
        path.write_text(path.read_text().replace("Kubernetes", "Modified"))
    else:
        path = data / retro.NAMES[0] / "audio/libri-1-2-3.wav"
        signal, rate = sf.read(path)
        sf.write(path, signal * 0.5, rate, subtype="PCM_16")
    before = sidecars(data)
    with pytest.raises(ValueError):
        retro.update(data, tmp_path / "reports", apply=True)
    assert sidecars(data) == before
    assert not (tmp_path / "reports").exists()
