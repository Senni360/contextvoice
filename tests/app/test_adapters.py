"""Offline validation of the parallel decoder worker's class contracts."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

from contextvoice.app.pipeline import PipelineOptions, create_pipeline
from contextvoice.types import Candidate, RichTranscript, Span, Transcript


def install_plugins(monkeypatch, decoder_class, name):
    asr = ModuleType("test_adapter_asr")

    class Engine:
        def transcribe(self, audio, ctx):
            return Transcript("use state", nbest=[("useState", -0.1)])

    asr.Engine = Engine
    decoder = ModuleType("contextvoice.decoder")
    setattr(decoder, name, decoder_class)
    monkeypatch.setitem(sys.modules, "test_adapter_asr", asr)
    monkeypatch.setitem(sys.modules, "contextvoice.decoder", decoder)


def test_rescore_class_result_is_fused_after_reranking(monkeypatch, audio):
    events = []

    class Rescorer:
        def __init__(self, model, chat_fn):
            assert model == "ollama/qwen2.5:3b"
            self.chat_fn = chat_fn

        def rescore(self, transcript, ctx):
            events.append("rescore")
            return SimpleNamespace(transcript=Transcript("useState"), status="selected")

    install_plugins(monkeypatch, Rescorer, "NBestRescorer")
    pipeline = create_pipeline(
        PipelineOptions(asr="test_adapter_asr:Engine", decoder="rescore", fusion="none")
    )
    pipeline.use_gpu_lock = False

    def fuse(transcript, phones, ctx):
        events.append("fusion")
        assert transcript.text == "useState"
        return RichTranscript(
            [Span(transcript.text, 0, 0.1, [Candidate("useState now", 1)])], transcript
        )

    pipeline.fusion = fuse
    result = pipeline.transcribe(audio)
    assert result.text == "useState now"
    assert events == ["rescore", "fusion"]
    assert result.to_dict()["stage_status"]["decoder"] == "selected"


def test_span_decoder_uses_fused_ambiguities_and_reports_fallback(monkeypatch, audio):
    class SpanDecoder:
        def __init__(self, model, chat_fn):
            pass

        def decode(self, rich, ctx):
            assert rich.spans[0].ambiguous
            return SimpleNamespace(rich=rich, status="fallback:TimeoutError")

        def transcribe(self, *args):
            raise AssertionError("fusion spans should be used")

    install_plugins(monkeypatch, SpanDecoder, "ConstrainedSpanDecoder")
    pipeline = create_pipeline(
        PipelineOptions(asr="test_adapter_asr:Engine", decoder="decode", fusion="none")
    )
    pipeline.use_gpu_lock = False
    pipeline.fusion = lambda transcript, phones, ctx: RichTranscript(
        [Span("use state", 0, 0.1, [Candidate("useState", 0.8), Candidate("use state", 0.3)])],
        transcript,
        phones,
    )
    result = pipeline.transcribe(audio)
    assert result.text == "useState"
    assert result.stage_status["decoder"] == "fallback:TimeoutError"
    assert result.warnings


def test_span_decoder_builds_spans_without_fusion(monkeypatch, audio):
    class SpanDecoder:
        def __init__(self, model, chat_fn):
            pass

        def transcribe(self, transcript, phones, ctx):
            assert transcript.text == "use state"
            return SimpleNamespace(
                rich=RichTranscript(
                    [Span("use state", 0, 0.1, [Candidate("useState", 1)])], transcript, phones
                ),
                status="selected",
            )

    install_plugins(monkeypatch, SpanDecoder, "ConstrainedSpanDecoder")
    pipeline = create_pipeline(
        PipelineOptions(asr="test_adapter_asr:Engine", decoder="decode", fusion="none")
    )
    pipeline.use_gpu_lock = False
    assert pipeline.transcribe(audio).text == "useState"


def test_decoder_chat_uses_app_tag_without_network(monkeypatch):
    from contextvoice import llm
    from contextvoice.app.pipeline import _application_chat

    calls = []
    monkeypatch.setattr(llm, "chat", lambda messages, **kwargs: calls.append(kwargs))
    _application_chat([], model="ollama/qwen2.5:3b", tag="decoder")
    assert calls == [{"model": "ollama/qwen2.5:3b", "tag": "app"}]
