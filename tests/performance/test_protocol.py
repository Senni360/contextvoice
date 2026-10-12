import importlib.util
from pathlib import Path

import pytest


def load_protocol():
    path = Path(__file__).resolve().parents[2] / "scripts/performance_protocol.py"
    spec = importlib.util.spec_from_file_location("performance_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


protocol = load_protocol()


def test_selection_uses_only_duration_id_and_voice():
    rows = [
        {
            "id": f"{speaker}-{index}",
            "speaker": speaker,
            "split": split,
            "text": "unseen",
            "target_terms": ["arbitrary"],
        }
        for split in ["dev", "test"]
        for speaker in ["b", "a"]
        for index in range(4)
    ]
    duration = lambda row: 5 + int(row["id"][-1]) / 10
    first = protocol.select_clips(rows, duration, 6)
    for row in rows:
        row["text"] = "different reference"
        row["target_terms"] = []
    second = protocol.select_clips(list(reversed(rows)), duration, 6)
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert [row["id"] for row in second] == ["a-0", "b-0", "a-1", "b-1", "a-2", "b-2"]
    assert all(row["split"] == "dev" for row in second)


def test_selection_rejects_single_voice_and_insufficient_duration():
    rows = [{"id": str(index), "speaker": "one", "split": "dev"} for index in range(3)]
    with pytest.raises(ValueError):
        protocol.select_clips(rows, lambda _: 5, 2)
    with pytest.raises(ValueError):
        protocol.select_clips(rows, lambda _: 10, 2)


def test_authorization_gate_precedes_gpu_work(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "AUTHORIZATION", tmp_path / "authorization.json")
    protocol.require_gpu_authorization("cpu")
    with pytest.raises(PermissionError):
        protocol.require_gpu_authorization("cuda")
    protocol.AUTHORIZATION.write_text("{}")
    protocol.require_gpu_authorization("cuda")


def test_output_rejects_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "OUTPUT", tmp_path / "owned")
    with pytest.raises(ValueError):
        protocol.output_path(tmp_path / "unowned.json")


def test_percentiles_and_quality_do_not_claim_joint_success():
    rows = [
        {
            "phase": "warm",
            "context_mode": "fresh",
            "id": str(index),
            "speaker": "a",
            "wall_ms": latency,
            "timings_ms": {"asr": latency},
            "quality": {
                "target_count": 1,
                "target_hits": 0,
                "reference_words": 2,
                "word_errors": 1,
                "term_fa": 0,
            },
        }
        for index, latency in enumerate([100, 300, 200])
    ]
    result = protocol.summarize(rows)["warm/fresh"]
    assert result["wall_p50_ms"] == 200
    assert result["wall_p95_ms"] == 290
    assert result["term_acc"] == 0
    assert result["wer"] == 0.5
    assert result["under_1500ms"] == 3
    assert "success" not in result


def test_freeze_refuses_replacement_and_checks_actual_audio(tmp_path, monkeypatch):
    import json

    import numpy as np
    import soundfile as sf

    monkeypatch.setattr(protocol, "OUTPUT", tmp_path)
    rows = []
    for index in range(2):
        filename = f"{index}.wav"
        sf.write(tmp_path / filename, np.zeros(80000, dtype=np.float32), 16000)
        rows.append({"id": str(index), "speaker": str(index), "split": "dev", "audio": filename})
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(row) for row in rows))
    destination = tmp_path / "freeze.json"
    protocol.freeze(manifest, destination, 2)
    protocol.load_selection(destination)
    with pytest.raises(FileExistsError):
        protocol.freeze(manifest, destination, 2)
    sf.write(tmp_path / "0.wav", np.ones(80000, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="audio changed"):
        protocol.load_selection(destination)
