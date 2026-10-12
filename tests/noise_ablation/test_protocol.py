import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "noise_protocol", Path(__file__).parents[2] / "scripts/noise_protocol.py"
)
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


def test_duplicate_cache_ids_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        protocol.unique([{"id": "same"}, {"id": "same"}])


def test_retry_truth_discarded(tmp_path):
    path = tmp_path / "retry.json"
    path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "id": "x",
                        "reference": "SECRET",
                        "target_terms": ["SECRET"],
                        "no_context": {
                            "transcript": {"text": "heard", "words": []},
                            "metrics": {"truth": "SECRET"},
                        },
                    }
                ]
            }
        )
    )
    records, provenance = protocol.load_asr(path)
    assert "SECRET" not in json.dumps(records)
    assert records["x"]["audio_sha256"] is None
    assert provenance["sha256"] == protocol.sha256(path)


def test_phone_hash_mismatch_rejected(tmp_path):
    path = tmp_path / "phones.jsonl"
    path.write_text(json.dumps({"id": "x", "audio_sha256": "wrong"}) + "\n")
    with pytest.raises(ValueError, match="hash mismatch"):
        protocol.load_phones(path, {"x": {"audio_sha256": "correct"}})


def dataset(tmp_path, *, noisy_split="dev", include_noise=True):
    manifest, metadata = [], []
    for condition in ("clean", "noise") if include_noise else ("clean",):
        uid = f"pair-{condition}"
        split = "dev" if condition == "clean" else noisy_split
        shared = {
            "id": uid,
            "split": split,
            "speaker": "voice",
            "text": "heard",
            "target_terms": [],
        }
        manifest.append({**shared, "audio": f"{uid}.wav", "source": "synthetic"})
        metadata.append(
            {
                **shared,
                "condition": condition,
                "group_id": "pair",
                "family": "family",
                "voice": "voice",
                "noise_snr_db": None if condition == "clean" else 18,
                "audio_sha256": "hash",
                "spoken": "heard",
                "category": "negative",
                "speed": 1,
                "duration_s": 1,
            }
        )
    for name, rows in [("manifest", manifest), ("metadata", metadata)]:
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_incomplete_manifest_pair_rejected(tmp_path):
    dataset(tmp_path, include_noise=False)
    with pytest.raises(ValueError, match="missing clean/noise"):
        protocol.load_dataset(tmp_path, verify_audio=False)


def test_split_sibling_leak_rejected(tmp_path):
    dataset(tmp_path, noisy_split="test")
    with pytest.raises(ValueError, match="pair split differs"):
        protocol.load_dataset(tmp_path, verify_audio=False)


def test_phone_pair_same_recognizer_required(tmp_path):
    path = tmp_path / "phones.jsonl"
    rows = [
        {
            "id": uid,
            "audio_sha256": uid,
            "model_id": model,
            "model_revision": "revision",
            "model_sha256": "weights",
            "phones": {"engine": "real"},
            "device": "cpu",
            "config": {},
        }
        for uid, model in [("clean", "model1"), ("noise", "model2")]
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="configurations differ"):
        protocol.load_phones(
            path, {uid: {"audio_sha256": uid, "group_id": "pair"} for uid in ["clean", "noise"]}
        )
