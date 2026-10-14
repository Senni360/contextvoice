import importlib.util
import json
import wave
from array import array
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    "uservoice_package", Path(__file__).parents[2] / "scripts/uservoice_package.py")
package = importlib.util.module_from_spec(spec)
spec.loader.exec_module(package)


def fixture(root, rows=None):
    root.mkdir(exist_ok=True)
    rows = rows or [{"id": "clip-1", "audio": "one.wav", "text": "Rename useState.",
                     "spoken": "Rename use state.", "target_terms": ["useState"],
                     "trap_terms": ["Claude"], "split": "test", "family_id": "source-1",
                     "source": "synthetic", "label_provenance": "intended_synthesis_text"}]
    for row in rows:
        with wave.open(str(root / row["audio"]), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(array("h", [0, 1200, 0, -1200] * 40).tobytes())
    (root / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def test_reports_integrity_without_private_text(tmp_path):
    root = tmp_path / "dataset"
    fixture(root)
    report = package.audit(root, hash_audio=True)
    assert report["samples"] == 1 and report["target_terms"] == 1
    assert len(report["audio_sha256"]["one.wav"]) == 64
    assert "Rename" not in json.dumps(report)
    assert "not_user_gold" in report["label_limit"]


@pytest.mark.parametrize("change,error", [
    ({"split": "train"}, "source_family_crosses_splits"),
    ({"split": "train", "family_id": "other"}, "equivalent_text_crosses_splits"),
    ({"label_provenance": "user-gold"}, "gold_requires_explicit_user_review_id"),
    ({"target_terms": ["Missing"]}, "target_absent_from_text"),
    ({"trap_terms": ["useState"]}, "trap_present_in_text"),
])
def test_rejects_invalid_labels_and_split_leakage(tmp_path, change, error):
    root = tmp_path / "dataset"
    rows = fixture(root)
    other = {**rows[0], "id": "clip-2", "audio": "two.wav", **change}
    fixture(root, rows + [other])
    with pytest.raises(ValueError, match=error):
        package.audit(root)


@pytest.mark.parametrize("value", ["../outside.wav", "C:\\audio.wav", "D:audio.wav", "/audio.wav"])
def test_audio_path_cannot_escape(tmp_path, value):
    with pytest.raises(ValueError):
        package.local_audio(tmp_path, value)


def test_detects_truncated_audio(tmp_path):
    root = tmp_path / "dataset"
    fixture(root)
    path = root / "one.wav"
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(ValueError, match="truncated_audio"):
        package.audit(root)


def test_group_budget_includes_models_outside_audio(tmp_path):
    root = tmp_path / "dataset"
    fixture(root)
    (tmp_path / "model.bin").write_bytes(b"x" * 1000)
    with pytest.raises(ValueError, match="storage_budget"):
        package.audit(root, budget_root=tmp_path, max_gb=0.000001)


def test_source_identity_cannot_bypass_family_split_check(tmp_path):
    root = tmp_path / "dataset"
    rows = fixture(root)
    rows[0]["source_id"] = "origin-1"
    other = {**rows[0], "id": "clip-2", "audio": "two.wav", "split": "train",
             "family_id": "other-family", "text": "Other instruction.",
             "spoken": "Other instruction.", "target_terms": []}
    fixture(root, rows + [other])
    with pytest.raises(ValueError, match="source_id_crosses_splits"):
        package.audit(root)


def test_source_gold_provenance_does_not_claim_generated_gold(tmp_path):
    root = tmp_path / "dataset"
    rows = fixture(root)
    rows[0]["label_provenance"] = {"kind": "intended_source", "origin": "old_gold_text",
                                    "audio_verified": False}
    fixture(root, rows)
    assert package.audit(root)["samples"] == 1


def test_empty_signal_requires_synthesis_retry(tmp_path):
    root = tmp_path / "dataset"
    fixture(root)
    with wave.open(str(root / "one.wav"), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 160)
    with pytest.raises(ValueError, match="silent_audio"):
        package.audit(root)
