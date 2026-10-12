"""Tensor lifetime at cleanup boundaries, using mocked native objects only."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.phonetics import PhonemeEngine


@pytest.mark.parametrize(
    "failure",
    [None, "transfer", "inference", "numpy", "decode", "chained", "generator", "interrupt"],
)
def test_tensor_references_released_before_every_cuda_cleanup_step(monkeypatch, failure):
    state = {"locked": False, "live": 0, "events": []}

    def cleaned(event):
        assert state["locked"] and state["live"] == 0
        state["events"].append(event)

    @contextmanager
    def guard(**kwargs):
        state["locked"] = True
        try:
            yield
        finally:
            cleaned("unlock")
            state["locked"] = False

    class Tensor:
        def __init__(self):
            self.allocated = False

        def to(self, device):
            assert state["locked"]
            self.allocated = True
            state["live"] += 1
            if failure == "transfer":
                raise RuntimeError("transfer failed")
            return self

        def __getitem__(self, index):
            return self

        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            if failure == "numpy":
                raise RuntimeError("numpy failed")
            return np.array([[0, np.nan if failure == "decode" else 2]], np.float32)

        def __del__(self):
            if self.allocated:
                state["live"] -= 1

    def fail_with_chained_tensor():
        intermediate = Tensor().to("cuda")
        assert intermediate.allocated
        raise RuntimeError("inner inference failed")

    def failed_generator(tensor):
        # The nested generator captures a native object in a closure cell.
        def generate():
            assert tensor.allocated
            raise RuntimeError("generator failed")
            yield  # pragma: no cover

        return generate()

    class Model:
        config = NS(conv_stride=[320], pad_token_id=0)

        def to(self, device):
            if device == "cpu":
                cleaned("offload")
            else:
                assert state["locked"]
            return self

        def __call__(self, **kwargs):
            if failure == "inference":
                intermediate = Tensor().to("cuda")
                assert intermediate.allocated
                raise RuntimeError("inference failed")
            if failure == "chained":
                try:
                    fail_with_chained_tensor()
                except RuntimeError as error:
                    raise ValueError("chained inference failed") from error
            if failure == "generator":
                return next(failed_generator(Tensor().to("cuda")))
            if failure == "interrupt":
                raise KeyboardInterrupt("inference interrupted")
            return NS(logits=Tensor().to("cuda"))

    @contextmanager
    def inference_mode():
        yield

    torch = NS(
        device=lambda value: NS(type=value),
        inference_mode=inference_mode,
        cuda=NS(empty_cache=lambda: cleaned("cache")),
        _C=NS(_cuda_clearCublasWorkspaces=lambda: cleaned("workspaces")),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = PhonemeEngine(device="cuda", chunk_seconds=0.1)
    engine._model = Model()
    engine._extractor = lambda *a, **k: {"input_values": Tensor()}
    engine._tokenizer = NS(get_vocab=lambda: {"<pad>": 0, "p": 1}, all_special_ids=[0])
    audio = np.zeros(3200, np.float32)
    if failure is None:
        result = engine.recognize(audio)
        assert [p.symbol for p in result.phones] == ["p", "p"]
        assert [p.start for p in result.phones] == pytest.approx([0, 0.1])
        assert [p.end for p in result.phones] == pytest.approx([0.02, 0.12])
    else:
        with pytest.raises((RuntimeError, ValueError, KeyboardInterrupt)) as caught:
            engine.recognize(audio)
        assert caught.value.__traceback__ is not None
        assert any("Phonetics stack" in note for note in caught.value.__notes__)
        if failure == "chained":
            assert str(caught.value.__cause__) == "inner inference failed"
            assert caught.value.__cause__.__traceback__ is None
            assert any(
                "fail_with_chained_tensor" in note for note in caught.value.__cause__.__notes__
            )
    assert state["events"] == ["offload", "workspaces", "cache", "unlock"]
    assert state["live"] == 0 and not state["locked"]
