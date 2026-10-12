"""Device selection and failure lifetime regressions; no GPU or model required."""

import builtins
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest

from contextvoice.asr import ParakeetEngine, WhisperEngine


@pytest.mark.parametrize("engine_cls", [WhisperEngine, ParakeetEngine])
def test_auto_cpu_without_torch_or_gpu_guard(monkeypatch, engine_cls, tmp_path):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "torch":
            pytest.fail("Auto CPU imported torch")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.setattr("contextvoice.util.gpu_lock", lambda **kw: pytest.fail("CPU GPU lock"))
    monkeypatch.setitem(sys.modules, "ctranslate2", NS(get_cuda_device_count=lambda: 0))
    monkeypatch.setitem(
        sys.modules, "onnxruntime", NS(get_available_providers=lambda: ["CPUExecutionProvider"])
    )
    monkeypatch.setattr(sys.modules["onnxruntime"], "SessionOptions", NS, raising=False)
    calls = []

    def whisper_factory(*args, **kwargs):
        calls.append(kwargs)
        return NS(transcribe=lambda *a, **kw: (iter([]), NS()))

    def parakeet_factory(*args, **kwargs):
        calls.append(kwargs)
        backend = NS(recognize=lambda *a, **kw: "hello")
        return NS(with_timestamps=lambda: backend)

    monkeypatch.setitem(sys.modules, "faster_whisper", NS(WhisperModel=whisper_factory))
    monkeypatch.setitem(sys.modules, "onnx_asr", NS(load_model=parakeet_factory))
    engine = engine_cls(device="auto", model_dir=tmp_path, cpu_threads=2)
    assert engine._effective_device is None
    for _ in range(2):
        engine.transcribe(np.zeros(16, np.float32))
    assert engine.effective_device == "cpu" and engine.loaded and len(calls) == 1
    if engine_cls is WhisperEngine:
        assert calls[0]["device"] == "cpu" and calls[0]["compute_type"] == "int8"
        assert calls[0]["cpu_threads"] == 2
    else:
        assert calls[0]["providers"] == ["CPUExecutionProvider"]
        assert calls[0]["sess_options"].intra_op_num_threads == 2
        assert calls[0]["sess_options"].inter_op_num_threads == 1
    engine.close()
    assert not engine.loaded


@pytest.mark.parametrize("engine_cls", [WhisperEngine, ParakeetEngine])
@pytest.mark.parametrize("torch_available", [False, True])
def test_auto_checks_actual_cuda_availability(monkeypatch, engine_cls, torch_available):
    monkeypatch.setitem(sys.modules, "ctranslate2", NS(get_cuda_device_count=lambda: 1))
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        NS(get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    )
    monkeypatch.setitem(sys.modules, "torch", NS(cuda=NS(is_available=lambda: torch_available)))
    engine = engine_cls(device="auto")
    assert engine.effective_device == ("cuda" if torch_available else "cpu")


@pytest.mark.parametrize("failure", ["conversion", "generator", "close"])
@pytest.mark.parametrize("session", [False, True])
def test_whisper_stream_failure_destroys_native_backend_while_locked(monkeypatch, failure, session):
    state = {"depth": 0, "destroyed": None}

    @contextmanager
    def guard(**kwargs):
        state["depth"] += 1
        try:
            yield
        finally:
            state["depth"] -= 1

    class Backend:
        def transcribe(self, *args, **kwargs):
            def segments():
                assert self is not None
                if failure == "generator":
                    raise ValueError("generator failed")
                if failure == "close":
                    try:
                        yield NS(
                            text="hello",
                            words=[
                                NS(
                                    word="hello",
                                    start=0,
                                    end=0.1,
                                    probability="invalid",
                                    owner=self,
                                )
                            ],
                        )
                    finally:
                        raise ValueError("close failed")
                    return
                yield NS(
                    text="hello",
                    words=[NS(word="hello", start=0, end=0.1, probability="invalid", owner=self)],
                    owner=self,
                )

            return segments(), NS(owner=self)

        def __del__(self):
            state["destroyed"] = state["depth"] > 0

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = WhisperEngine(device="cuda", backend_factory=lambda *a, **kw: Backend())
    with pytest.raises(ValueError) as caught:
        with engine.session() if session else nullcontext():
            engine.transcribe(np.zeros(1600, np.float32))
    assert any("ASR stack" in note for note in caught.value.__notes__)
    assert not engine.loaded and state["destroyed"] is True and state["depth"] == 0


@pytest.mark.parametrize("failure", ["conversion", "recognize", "timestamps"])
@pytest.mark.parametrize("session", [False, True])
def test_parakeet_failure_destroys_backend_inside_lock(monkeypatch, failure, session):
    state = {"depth": 0, "destroyed": None}

    @contextmanager
    def guard(**kwargs):
        state["depth"] += 1
        try:
            yield
        finally:
            state["depth"] -= 1

    class Backend:
        def with_timestamps(self):
            if failure == "timestamps":
                raise ValueError("timestamps failed")
            return self

        def recognize(self, *args, **kwargs):
            if failure == "recognize":
                raise ValueError("recognize failed")
            return NS(text="hello", tokens=[" hello"], timestamps=["invalid"], owner=self)

        def __del__(self):
            state["destroyed"] = state["depth"] > 0

    monkeypatch.setattr("contextvoice.util.gpu_lock", guard)
    engine = ParakeetEngine(device="cuda", backend_factory=lambda *a, **kw: Backend())
    with pytest.raises(ValueError) as caught:
        with engine.session() if session else nullcontext():
            engine.transcribe(np.zeros(1600, np.float32))
    assert caught.value.__traceback__ is not None
    assert not engine.loaded and state == {"depth": 0, "destroyed": True}


@pytest.mark.parametrize("engine_cls", [WhisperEngine, ParakeetEngine])
def test_auto_cuda_capability_without_torch_resolves_cpu(monkeypatch, engine_cls):
    monkeypatch.setitem(sys.modules, "ctranslate2", NS(get_cuda_device_count=lambda: 1))
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        NS(get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    )
    monkeypatch.setitem(sys.modules, "torch", None)
    assert engine_cls(device="auto").effective_device == "cpu"


def test_context_hints_share_decoder_token_budget():
    from contextvoice.asr.whisper import bounded_hints

    # Character tokenizer deliberately makes small strings consume many tokens.
    tokenizer = NS(encode=lambda text, **kw: NS(ids=list(text)), decode=lambda ids: "".join(ids))
    prompt, hotwords = bounded_hints(tokenizer, "summary " * 100, "APIClient, " * 100)
    assert len(tokenizer.encode(" " + prompt).ids) <= 96
    assert len(tokenizer.encode(" " + hotwords).ids) <= 96
    assert prompt.startswith("summary") and hotwords.startswith("APIClient")
    assert bounded_hints(tokenizer, "React hooks", "useState") == ("React hooks", "useState")
