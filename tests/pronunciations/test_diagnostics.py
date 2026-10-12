import hashlib
import json
import runpy
from pathlib import Path

import pytest


MODULE = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/pronunciation_diagnostics.py")
)


def cache_fixture(tmp_path):
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"encoded audio fixture; no recognition in this test")
    row = {
        "id": "clip",
        "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
        "audio_sha256_format": "encoded WAV file bytes",
        "model_id": "saved-recognizer",
        "model_revision": "pinned",
        "model_sha256": "recorded-model-hash",
        "phones": {
            "phones": [{"symbol": "p", "start": 0.1, "end": 0.2, "prob": 0.9}],
            "engine": "saved",
        },
    }
    cache = tmp_path / "phones.jsonl"
    cache.write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest = [{"id": "clip", "audio": "clip.wav", "split": "dev"}]
    return cache, manifest, row


def test_cached_phone_audio_binding_fails_on_mismatched_wav(tmp_path):
    cache, manifest, row = cache_fixture(tmp_path)
    assert MODULE["verified_cache"](cache, manifest, tmp_path)["clip"] == row
    (tmp_path / "clip.wav").write_bytes(b"different utterance")
    with pytest.raises(ValueError, match="audio hash mismatch"):
        MODULE["verified_cache"](cache, manifest, tmp_path)


def test_reference_poison_cannot_become_phone_evidence(tmp_path):
    _, _, row = cache_fixture(tmp_path)
    before = MODULE["phone_sequence"](row)
    row["reference_ipa"] = "FAKE reference labels"
    row["diagnostics"] = {"ipa": "FAKE alternate labels"}
    row["spoken_reference"] = "wrong query"
    assert MODULE["phone_sequence"](row) == before


def test_missing_and_duplicate_cache_rows_fail_closed(tmp_path):
    cache, manifest, row = cache_fixture(tmp_path)
    cache.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="missing recognized phone"):
        MODULE["verified_cache"](cache, manifest, tmp_path)
    cache.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        MODULE["verified_cache"](cache, manifest, tmp_path)


@pytest.mark.parametrize(
    "field,value", [("prob", -1), ("start", -1), ("end", 0), ("prob", float("nan"))]
)
def test_invalid_saved_phone_event_rejected(tmp_path, field, value):
    _, _, row = cache_fixture(tmp_path)
    row["phones"]["phones"][0][field] = value
    with pytest.raises(ValueError, match="invalid recognized phone"):
        MODULE["phone_sequence"](row)


def test_only_explicit_dev_rows_are_ranked():
    manifest = [
        {"id": "development", "split": "dev"},
        {"id": "heldout", "split": "test"},
        {"id": "unspecified"},
        {"id": "training", "split": "train"},
    ]
    assert MODULE["dev_rows"](manifest) == [manifest[0]]
