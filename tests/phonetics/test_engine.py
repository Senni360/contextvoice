import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.phonetics import PhonemeEngine
from contextvoice.phonetics.engine import decode_ctc


def _logits(ids):
    logits = np.full((len(ids), 5), -10, dtype=np.float32)
    logits[np.arange(len(ids)), ids] = 10
    return logits


def test_ctc_collapse_blanks_special_tokens_and_timings():
    seq = decode_ctc(
        _logits([0, 1, 1, 0, 1, 2, 2, 4]),
        {0: "<pad>", 1: "p", 2: "aɪ", 4: "<unk>"},
        blank_id=0,
        frame_stride=0.02,
        duration=0.15,
        special_ids={4},
    )
    assert [p.symbol for p in seq.phones] == ["p", "p", "aɪ"]
    assert [(p.start, p.end) for p in seq.phones] == [(0.02, 0.06), (0.08, 0.1), (0.1, 0.14)]
    assert all(p.prob > 0.99 for p in seq.phones)


def test_ctc_clips_last_frame_and_accepts_empty_logits():
    seq = decode_ctc(_logits([1, 1]), {1: "p"}, blank_id=0, frame_stride=0.02, duration=0.03)
    assert seq.phones[0].end == 0.03
    assert decode_ctc(np.empty((0, 5)), {}, blank_id=0, frame_stride=0.02, duration=0).phones == []
    assert (
        decode_ctc(_logits([0, 0]), {}, blank_id=0, frame_stride=0.02, duration=0.04).phones == []
    )


def test_ctc_ignores_word_delimiters_and_whitespace():
    seq = decode_ctc(
        _logits([1, 2, 3, 4]),
        {1: "p", 2: "|", 3: " ", 4: "æ"},
        blank_id=0,
        frame_stride=0.02,
        duration=0.08,
    )
    assert seq.ipa == "p æ"
    assert [(p.start, p.end) for p in seq.phones] == [(0, 0.02), (0.06, 0.08)]


@pytest.mark.parametrize("stride,duration", [(float("nan"), 1), (0.02, float("inf"))])
def test_ctc_rejects_nonfinite_timing_parameters(stride, duration):
    with pytest.raises(ValueError, match="finite"):
        decode_ctc(_logits([1]), {1: "p"}, blank_id=0, frame_stride=stride, duration=duration)


@pytest.mark.parametrize(
    "audio",
    [
        np.ones((2, 500), dtype=np.float32),
        np.ones(500, dtype=np.int16),
        np.array([np.nan], dtype=np.float32),
    ],
)
def test_engine_rejects_audio_outside_shared_contract(audio):
    with pytest.raises(ValueError):
        PhonemeEngine().recognize(audio)


def test_construct_and_empty_input_never_load_model():
    engine = PhonemeEngine()
    assert engine._model is None
    assert engine.recognize(np.zeros(399, dtype=np.float32)).phones == []
    assert engine._model is None


def test_local_model_loading_disables_tokenizer_g2p_and_reuses_weights(monkeypatch, tmp_path):
    calls = []
    model = SimpleNamespace(eval=lambda: "eval-model")

    def component(name, value):
        def load(model_id, **kwargs):
            calls.append((name, model_id, kwargs))
            return value

        return SimpleNamespace(from_pretrained=load)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            Wav2Vec2FeatureExtractor=component("extractor", "extractor"),
            Wav2Vec2PhonemeCTCTokenizer=component("tokenizer", "tokenizer"),
            Wav2Vec2ForCTC=component("model", model),
        ),
    )
    engine = PhonemeEngine("local-checkpoint", cache_dir=tmp_path, local_files_only=True)
    engine._load()
    engine._load()
    assert len(calls) == 3
    assert all(kwargs["local_files_only"] for _, _, kwargs in calls)
    assert all(kwargs["cache_dir"] == str(tmp_path) for _, _, kwargs in calls)
    assert calls[1][2]["do_phonemize"] is False
    assert (engine._extractor, engine._tokenizer, engine._model) == (
        "extractor",
        "tokenizer",
        "eval-model",
    )


@pytest.mark.parametrize("fail", [False, True])
def test_cuda_transfer_and_inference_are_locked_and_release_weights(monkeypatch, fail):
    import contextvoice

    state = {"locked": False, "devices": [], "emptied": False, "workspaces_cleared": False}

    @contextmanager
    def lock(timeout):
        state["locked"] = True
        try:
            yield
        finally:
            state["locked"] = False

    class Tensor:
        def __init__(self, data):
            self.data = data

        def to(self, device):
            assert state["locked"]
            return self

        def __getitem__(self, index):
            return Tensor(self.data[index])

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return self.data

    class Model:
        config = SimpleNamespace(conv_stride=[5, 2, 2, 2, 2, 2, 2], pad_token_id=0)

        def to(self, device):
            assert state["locked"]
            state["devices"].append(device)
            return self

        def __call__(self, **kwargs):
            assert state["locked"]
            if fail:
                raise RuntimeError("simulated model failure")
            return SimpleNamespace(logits=Tensor(_logits([1, 1])[None]))

    @contextmanager
    def inference_mode():
        yield

    def empty_cache():
        assert state["locked"]
        state["emptied"] = True

    def clear_workspaces():
        assert state["locked"]
        state["workspaces_cleared"] = True

    torch = SimpleNamespace(
        _C=SimpleNamespace(_cuda_clearCublasWorkspaces=clear_workspaces),
        device=lambda d: SimpleNamespace(type=d),
        inference_mode=inference_mode,
        cuda=SimpleNamespace(empty_cache=empty_cache),
    )
    util = SimpleNamespace(gpu_lock=lock)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "contextvoice.util", util)
    monkeypatch.setattr(contextvoice, "util", util, raising=False)
    engine = PhonemeEngine(device="cuda", chunk_seconds=0.1)
    engine._model = Model()
    engine._extractor = lambda *args, **kwargs: {"input_values": Tensor(np.zeros(1))}
    engine._tokenizer = SimpleNamespace(get_vocab=lambda: {"<pad>": 0, "p": 1}, all_special_ids=[0])
    audio = np.zeros(3200, dtype=np.float32)
    if fail:
        with pytest.raises(RuntimeError, match="simulated"):
            engine.recognize(audio)
    else:
        result = engine.recognize(audio)
        assert [p.start for p in result.phones] == [0, 0.1]
    assert state == {
        "locked": False,
        "devices": ["cuda", "cpu"],
        "emptied": True,
        "workspaces_cleared": True,
    }
