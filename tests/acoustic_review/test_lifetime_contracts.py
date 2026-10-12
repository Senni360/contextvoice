"""Independent lifetime/metadata counterexamples; every native object is mocked."""

import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.asr import ParakeetEngine, WhisperEngine
from contextvoice.asr.parakeet import timestamped_words
from contextvoice.phonetics import PhonemeEngine


@pytest.mark.parametrize("engine_cls", [WhisperEngine, ParakeetEngine])
def test_warm_session_serializes_competing_threads_and_destroys_under_guard(
    monkeypatch, engine_cls
):
    state = {"depth": 0, "loads": 0, "destroyed": [], "calls": []}
    attempted, completed = threading.Event(), threading.Event()

    @contextmanager
    def guard(**kwargs):
        state["depth"] += 1
        try:
            yield
        finally:
            state["depth"] -= 1

    class Backend:
        def __init__(self):
            assert state["depth"] > 0
            state["loads"] += 1

        def with_timestamps(self):
            return self

        def transcribe(self, audio, **kwargs):
            assert state["depth"] > 0
            state["calls"].append(threading.get_ident())
            return iter([]), NS()

        def recognize(self, audio, **kwargs):
            assert state["depth"] > 0
            state["calls"].append(threading.get_ident())
            return "hello"

        def __del__(self):
            state["destroyed"].append(state["depth"] > 0)

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = engine_cls(device="cuda", backend_factory=lambda *a, **k: Backend())
    audio = np.zeros(1600, np.float32)

    def competitor():
        attempted.set()
        engine.transcribe(audio)
        completed.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        with engine.session():
            engine.transcribe(audio)
            future = pool.submit(competitor)
            assert attempted.wait(2)
            assert not completed.wait(0.05)
            with engine.session():
                engine.transcribe(audio)
            assert engine.loaded and state["loads"] == 1
        future.result(timeout=5)
    assert completed.is_set() and not engine.loaded
    assert state["loads"] == 2 and state["destroyed"] == [True, True]
    assert state["depth"] == 0 and len(set(state["calls"])) == 2


@pytest.mark.xfail(
    strict=True, reason="A1: phonetics exception traceback retains CUDA input/output"
)
@pytest.mark.parametrize("failure", ["inference", "decode"])
def test_phonetics_failure_frees_tensor_references_before_unlock(monkeypatch, failure):
    state = {"locked": False, "live": 0, "live_at_unlock": None, "devices": []}

    @contextmanager
    def guard(**kwargs):
        state["locked"] = True
        try:
            yield
        finally:
            state["live_at_unlock"] = state["live"]
            state["locked"] = False

    class Tensor:
        def __init__(self, data):
            self.data = data
            self.allocated = False

        def to(self, device):
            assert state["locked"]
            if not self.allocated:
                self.allocated = True
                state["live"] += 1
            return self

        def __getitem__(self, index):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.full((1, 2), np.nan, np.float32)

        def __del__(self):
            if self.allocated:
                state["live"] -= 1

    class Model:
        config = NS(conv_stride=[320], pad_token_id=0)

        def to(self, device):
            assert state["locked"]
            state["devices"].append(device)
            return self

        def __call__(self, **kwargs):
            if failure == "inference":
                raise RuntimeError("synthetic inference failure")
            return NS(logits=Tensor(None).to("cuda"))

    @contextmanager
    def inference_mode():
        yield

    torch = NS(
        device=lambda value: NS(type=value),
        inference_mode=inference_mode,
        cuda=NS(empty_cache=lambda: None),
        _C=NS(_cuda_clearCublasWorkspaces=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = PhonemeEngine(device="cuda")
    engine._model = Model()
    engine._extractor = lambda *a, **k: {"input_values": Tensor(None)}
    engine._tokenizer = NS(get_vocab=lambda: {"<pad>": 0, "p": 1}, all_special_ids=[0])
    with pytest.raises((RuntimeError, ValueError)) as caught:
        engine.recognize(np.zeros(1600, np.float32))
    assert caught.value is not None  # A caller legitimately retains the exception.
    assert state["devices"] == ["cuda", "cpu"]
    assert state["live_at_unlock"] == 0
    assert state["live"] == 0


@pytest.mark.xfail(strict=True, reason="A2: Whisper forwards out-of-contract word probabilities")
@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf")])
def test_whisper_rejects_invalid_word_probability(probability):
    def transcribe(*args, **kwargs):
        word = NS(word="hello", start=0, end=0.1, probability=probability)
        return iter([NS(text="hello", words=[word])]), NS()

    engine = WhisperEngine(device="cpu", backend_factory=lambda *a, **k: NS(transcribe=transcribe))
    with pytest.raises(ValueError):
        engine.transcribe(np.zeros(1600, np.float32))


@pytest.mark.parametrize("scores,expected", [([0, -math.inf], 0), ([-1, -3], math.exp(-2))])
def test_parakeet_confidence_is_geometric_token_score_not_calibration(scores, expected):
    result = NS(tokens=[" hello", "world"], timestamps=[0.1, 0.2], logprobs=scores)
    word = timestamped_words(result, 20)[0]
    assert word.text == "helloworld" and word.prob == pytest.approx(expected)
    assert word.start == 0.1 and word.end == 20  # Includes unobserved trailing silence.


def test_fusion_does_not_use_word_alignment_when_text_disagrees():
    from contextvoice.fusion import fuse
    from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp

    transcript = Transcript("off provider!", [WordHyp("different text", 0, 0.4, 0.1)])
    phones = PhoneSeq([Phone("a", 0, 0.2), Phone("b", 0.2, 0.4)])
    ctx = ContextBundle([Term("AuthProvider", spoken_forms=["auth provider"], ipa="a b")])
    rich = fuse(transcript, phones, ctx, g2p=lambda value: "a b")
    assert rich.plain() == transcript.text
    assert rich.base is transcript
