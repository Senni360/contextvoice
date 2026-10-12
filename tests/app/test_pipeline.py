from __future__ import annotations

import sys
from contextlib import contextmanager
from types import ModuleType

import numpy as np
import pytest

from contextvoice.app.pipeline import (
    CloudNotAllowed,
    ComponentUnavailable,
    Pipeline,
    PipelineError,
    PipelineOptions,
    create_pipeline,
    normalize_audio,
)
from contextvoice.types import Candidate, Phone, PhoneSeq, RichTranscript, Span, Transcript


def test_full_injected_pipeline_uses_shared_types_and_recovers_term(asr, audio, context):
    events = []

    class Phones:
        def recognize(self, samples):
            assert samples.dtype == np.float32
            events.append("phones")
            return PhoneSeq([Phone("s", 0, 0.1)])

    def collect(repo, markdown, chat):
        assert repo == "repo"
        events.append("collect")
        return context

    def fuse(transcript, phones, ctx):
        assert ctx is context and phones.ipa == "s"
        events.append("fuse")
        return RichTranscript(
            [
                Span(
                    "rename use state",
                    0,
                    0.1,
                    [
                        Candidate("rename useState", 0.9, "context"),
                        Candidate(transcript.text, 0.3),
                    ],
                )
            ],
            transcript,
            phones,
        )

    def decode(rich, ctx, model):
        assert model.startswith("ollama/")
        events.append("decode")
        return rich

    def resolve(rich, ctx, model):
        events.append("resolve")
        return rich.plain() + " now"

    pipeline = Pipeline(
        asr,
        phonetic=Phones(),
        collector=collect,
        fusion=fuse,
        decoder=decode,
        resolver=resolve,
        use_gpu_lock=False,
    )
    result = pipeline.transcribe(audio, repo="repo")
    assert events == ["collect", "phones", "fuse", "decode", "resolve"]
    assert result.text == "rename useState now"
    assert "useState 0.90" in result.format("annotated")
    assert result.to_dict()["rich"]["base"]["engine"] == "offline-test"
    assert {
        "audio",
        "context",
        "asr",
        "phonetic",
        "fusion",
        "decoder",
        "resolver",
        "total",
    } <= result.timings_ms.keys()
    assert all(value >= 0 for value in result.timings_ms.values())


def test_pcm_stereo_is_scaled_before_averaging():
    pcm = np.array([[32767, 32767], [-32768, -32768]], dtype=np.int16)
    samples = normalize_audio(pcm, 16000)
    assert samples.shape == (2,)
    assert samples.dtype == np.float32
    assert np.allclose(samples, [32767 / 32768, -1])


def test_unsigned_pcm_is_centered():
    assert np.allclose(
        normalize_audio(np.array([0, 128, 255], dtype=np.uint8), 16000), [-1, 0, 127 / 128]
    )


def test_audio_is_resampled_to_contract(asr):
    pipeline = Pipeline(asr, use_gpu_lock=False)
    pipeline.transcribe(np.ones(800, dtype=np.float32), 8000)
    samples, _ = asr.calls[0]
    assert samples.shape == (1600,)
    assert samples.flags.c_contiguous


@pytest.mark.parametrize(
    "audio,sr",
    [
        ([], 16000),
        ([float("nan")], 16000),
        ([float("inf")], 16000),
        ([1], 0),
        (np.zeros((2, 2, 2)), 16000),
        (["oops"], 16000),
    ],
)
def test_invalid_audio_is_rejected_before_engine_call(pipeline, asr, audio, sr):
    with pytest.raises(PipelineError):
        pipeline.transcribe(np.asarray(audio), sr)
    assert not asr.calls


def test_injected_context_bypasses_collection(pipeline, asr, audio, context):
    pipeline.collector = lambda **kwargs: pytest.fail("must not collect")
    result = pipeline.transcribe(audio, ctx=context, repo="repo")
    assert asr.calls[0][1] is context
    assert result.context is context


def test_missing_optional_modules_warn_and_return_asr(monkeypatch, asr, audio):
    import contextvoice.app.pipeline as module

    def missing(targets):
        raise ComponentUnavailable("not merged")

    monkeypatch.setattr(module, "_symbol", missing)
    result = Pipeline(asr, auto_fusion=True, use_gpu_lock=False).transcribe(audio, repo="repo")
    assert result.text == "rename use state"
    assert len(result.warnings) == 2


def test_missing_required_engine_is_actionable(monkeypatch, audio):
    import contextvoice.app.pipeline as module

    monkeypatch.setattr(
        module,
        "_symbol",
        lambda targets: (_ for _ in ()).throw(ComponentUnavailable("ASR not merged")),
    )
    pipeline = create_pipeline()
    pipeline.use_gpu_lock = False
    with pytest.raises(ComponentUnavailable, match="ASR not merged"):
        pipeline.transcribe(audio)


def test_cloud_selection_requires_opt_in():
    with pytest.raises(CloudNotAllowed):
        create_pipeline(PipelineOptions(resolver="llm", model="cloud/model"))
    create_pipeline(PipelineOptions(resolver="llm", model="cloud/model", allow_cloud=True))


def test_injected_cloud_stage_requires_opt_in(asr):
    with pytest.raises(CloudNotAllowed):
        Pipeline(
            asr, resolver=lambda rich, ctx, model: "x", options=PipelineOptions(model="cloud/model")
        )


def test_gpu_lock_covers_lazy_construction_and_inference(monkeypatch, audio):
    from contextvoice import util

    active = False
    events = []

    @contextmanager
    def lock():
        nonlocal active
        active = True
        events.append("lock")
        try:
            yield
        finally:
            active = False
            events.append("unlock")

    class Engine:
        def __init__(self):
            assert active

        def transcribe(self, audio, ctx):
            assert active
            events.append("asr")
            return Transcript("ok")

    plugin = ModuleType("offline_asr")
    plugin.Engine = Engine
    monkeypatch.setitem(sys.modules, "offline_asr", plugin)
    monkeypatch.setattr(util, "gpu_lock", lock)
    result = create_pipeline(PipelineOptions(asr="offline_asr:Engine", fusion="none")).transcribe(
        audio
    )
    assert result.text == "ok"
    assert events == ["lock", "asr", "unlock"]


def test_loaded_llm_adapter_requires_explicit_model_parameter(monkeypatch, audio):
    plugin = ModuleType("offline_plugins")

    class Engine:
        def transcribe(self, audio, ctx):
            return Transcript("ok")

    plugin.Engine = Engine
    plugin.resolve = lambda rich, ctx: pytest.fail("unsafe default model must not be called")
    monkeypatch.setitem(sys.modules, "offline_plugins", plugin)
    pipeline = create_pipeline(
        PipelineOptions(
            asr="offline_plugins:Engine", fusion="none", resolver="offline_plugins:resolve"
        )
    )
    pipeline.use_gpu_lock = False
    with pytest.raises(PipelineError, match="explicit model"):
        pipeline.transcribe(audio)


def test_engine_return_contract_is_validated(asr, audio):
    asr.transcribe = lambda audio, ctx: "wrong contract"
    with pytest.raises(PipelineError, match="Transcript"):
        Pipeline(asr, use_gpu_lock=False).transcribe(audio)


def test_decoder_can_return_text(asr, audio):
    pipeline = Pipeline(asr, decoder=lambda rich, ctx: "corrected", use_gpu_lock=False)
    result = pipeline.transcribe(audio)
    assert result.text == "corrected"
    assert result.rich.base.text == "rename use state"
    assert result.rich.spans[0].candidates[0].source == "llm"


def test_exact_base_punctuation_is_preserved(asr, audio):
    asr.transcribe = lambda audio, ctx: Transcript("Use foo.bar(),  then stop!")
    assert Pipeline(asr, use_gpu_lock=False).transcribe(audio).text == "Use foo.bar(),  then stop!"
