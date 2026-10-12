import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.phonetics.onnx_engine import OnnxPhonemeEngine


def test_onnx_cpu_normalization_ctc_runs_and_lazy_reuse(monkeypatch, tmp_path):
    (tmp_path / "vocab.json").write_text(
        json.dumps(
            {
                "sample_rate": 16000,
                "blank_id": 0,
                "id_to_phoneme": {"0": "<pad>", "1": "p", "2": "æ"},
            }
        ),
        encoding="utf-8",
    )
    calls = []
    logits = np.full((1, 4, 3), -10, dtype=np.float32)
    logits[0, np.arange(4), [1, 1, 0, 2]] = 10

    class Session:
        def run(self, outputs, inputs):
            audio = inputs["input_values"]
            assert audio.shape == (1, 1600)
            assert abs(audio.mean()) < 1e-5
            assert audio.var() == pytest.approx(1, abs=1e-5)
            return [logits]

    def create_session(path, sess_options, providers):
        calls.append(path)
        assert providers == ["CPUExecutionProvider"]
        assert sess_options.intra_op_num_threads == 4
        assert sess_options.inter_op_num_threads == 1
        return Session()

    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions=SimpleNamespace,
            ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
            InferenceSession=create_session,
        ),
    )
    engine = OnnxPhonemeEngine(tmp_path, chunk_seconds=0.1)
    assert engine.recognize(np.zeros(399, dtype=np.float32)).phones == []
    assert not calls
    audio = np.linspace(-1, 1, 3200, dtype=np.float32)
    seq = engine.recognize(audio)
    assert seq.ipa == "p æ p æ"
    assert [p.start for p in seq.phones] == pytest.approx([0, 0.06, 0.1, 0.16])
    engine.recognize(audio)
    assert len(calls) == 1
    engine.close()
    assert engine._session is None


@pytest.mark.parametrize(
    "audio",
    [
        np.zeros(400, dtype=np.int16),
        np.zeros((2, 400), dtype=np.float32),
        np.array([np.nan], dtype=np.float32),
    ],
)
def test_onnx_rejects_invalid_audio_without_loading(audio):
    with pytest.raises(ValueError):
        OnnxPhonemeEngine("unused").recognize(audio)
