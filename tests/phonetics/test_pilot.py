import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from contextvoice.phonetics import onnx_engine
from contextvoice.types import Phone, PhoneSeq


def test_pilot_saves_reference_free_audio_outputs_and_context_only_matches(monkeypatch, tmp_path):
    sf = pytest.importorskip("soundfile")
    path = Path(__file__).parents[2] / "scripts" / "phonetics_pilot.py"
    spec = importlib.util.spec_from_file_location("phonetics_pilot_test", path)
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    dataset, model, output = tmp_path / "dataset", tmp_path / "model", tmp_path / "output"
    (dataset / "contexts").mkdir(parents=True)
    model.mkdir()
    (model / "export_meta.json").write_text('{"source_model": "test-model"}', encoding="utf-8")
    sf.write(dataset / "clip.wav", np.linspace(-1, 1, 1600, dtype=np.float32), 16000)
    record = {
        "id": "clip-1",
        "audio": "clip.wav",
        "context_id": "context-1",
        "spoken": "use state",
        "text": "useState",
        "target_terms": ["useState"],
    }
    (dataset / "manifest.jsonl").write_text(json.dumps(record), encoding="utf-8")
    (dataset / "contexts" / "context-1.json").write_text(
        json.dumps({"terms": [{"text": "cat", "ipa": "k æ t"}]}), encoding="utf-8"
    )
    calls = []

    class Engine:
        def __init__(self, *args, **kwargs):
            pass

        def recognize(self, audio):
            assert isinstance(audio, np.ndarray) and audio.shape == (1600,)
            calls.append("audio-only")
            return PhoneSeq(
                [Phone(p, i * 0.02, (i + 1) * 0.02) for i, p in enumerate(["k", "æ", "t"])],
                engine="test",
                latency_ms=1,
            )

        def close(self):
            calls.append("closed")

    monkeypatch.setattr(onnx_engine, "OnnxPhonemeEngine", Engine)
    monkeypatch.setattr(pilot, "version", lambda package: "test")
    monkeypatch.setattr(pilot, "g2p", lambda text: "j uː s s t eɪ t")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(path),
            "--backend",
            "onnx",
            "--model",
            str(model),
            "--dataset",
            str(dataset),
            "--output",
            str(output),
            "--limit",
            "1",
        ],
    )
    pilot.main()
    run = output / "cpu-onnx"
    saved = json.loads((run / "phones" / "clip-1.json").read_text(encoding="utf-8"))
    assert saved["audio_sha256"] == hashlib.sha256((dataset / "clip.wav").read_bytes()).hexdigest()
    assert saved["stage_latency_ms"]["phonetics"] == 1
    assert saved["phones"]["engine"] == "test"
    assert (
        not {"reference_spoken", "reference_ipa", "target_terms", "text", "spoken"} & saved.keys()
    )
    matches = json.loads((run / "matches" / "clip-1.json").read_text(encoding="utf-8"))
    assert [m["term"]["text"] for m in matches["matches"]] == ["cat"]
    assert not (output / "gpu-complete.json").exists()
    assert calls == ["audio-only", "audio-only", "closed"]
