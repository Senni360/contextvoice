"""Check real merged component APIs using only injected CPU backends."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from contextvoice.app.pipeline import Pipeline


def test_real_collector_and_whisper_contract_without_model_or_network(tmp_path, audio):
    asr = pytest.importorskip("contextvoice.asr")
    pytest.importorskip("contextvoice.context")
    (tmp_path / "AuthProvider.tsx").write_text(
        "export function AuthProvider() { const [user, setUser] = useState(null); }",
        encoding="utf-8",
    )
    calls = []

    class OfflineWhisperBackend:
        def transcribe(self, samples, **kwargs):
            calls.append(kwargs)
            words = [
                SimpleNamespace(word=" rename", start=0.0, end=0.03, probability=0.9),
                SimpleNamespace(word=" useState", start=0.03, end=0.1, probability=0.9),
            ]
            segments = [SimpleNamespace(text="rename useState", words=words)]
            return iter(segments), SimpleNamespace()

    engine = asr.WhisperEngine(
        device="cpu", backend_factory=lambda *args, **kwargs: OfflineWhisperBackend()
    )
    pipeline = Pipeline(engine, use_gpu_lock=False)
    try:
        result = pipeline.transcribe(audio, repo=tmp_path)
        assert result.text == "rename useState"
        assert "useState" in {term.text for term in result.context.terms}
        assert "useState" in calls[0]["hotwords"]
        assert result.rich.base.engine == "whisper"
    finally:
        engine.close()


def test_app_adapter_matches_actual_eval_output_contract(pipeline, audio, context):
    evaluation = pytest.importorskip("contextvoice.eval")
    output = pipeline.as_evaluator()(audio, context)
    assert isinstance(output, evaluation.PipelineOutput)
    assert output.transcript == "rename use state"
    assert output.stage_latencies_ms["asr"] >= 0


def test_real_fusion_and_resolver_with_mocked_local_chat(monkeypatch, asr, audio, context):
    import sys
    from types import ModuleType

    from contextvoice import llm, util
    from contextvoice.app import PipelineOptions, create_pipeline

    pytest.importorskip("contextvoice.fusion")
    pytest.importorskip("contextvoice.resolve")
    plugin = ModuleType("integration_asr")
    plugin.Engine = lambda: asr
    monkeypatch.setitem(sys.modules, "integration_asr", plugin)
    calls = []

    def chat(messages, model, **kwargs):
        assert model == "ollama/qwen2.5:3b"
        calls.append(kwargs["tag"])
        return SimpleNamespace(text='{"text":"rename useState now"}')

    from contextlib import nullcontext

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(util, "gpu_lock", lambda **kwargs: nullcontext())
    assembled = create_pipeline(PipelineOptions(asr="integration_asr:Engine", resolver="llm"))
    assembled.use_gpu_lock = False
    try:
        result = assembled.transcribe(audio, ctx=context)
        assert result.rich.plain() == "rename useState"
        assert result.text == "rename useState now"
        assert calls == ["resolver"]
    finally:
        assembled.close()


def test_actual_rescore_adapter_resolver_and_no_alternatives(monkeypatch, asr, audio, context):
    import json
    import sys
    from contextlib import nullcontext
    from types import ModuleType

    from contextvoice import llm, util
    from contextvoice.app import PipelineOptions, create_pipeline
    from contextvoice.types import Transcript

    plugin = ModuleType("real_decoder_asr")
    plugin.Engine = lambda: asr
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    calls = []

    def chat(messages, model, **kwargs):
        assert model == "ollama/qwen2.5:3b"
        calls.append(kwargs["tag"])
        if kwargs["tag"] == "app":
            payload = json.loads(messages[1]["content"])
            assert [h["text"] for h in payload["hypotheses"]] == ["use state", "useState"]
            return SimpleNamespace(text='{"scores":[{"id":0,"score":0},{"id":1,"score":1}]}')
        return SimpleNamespace(text='{"text":"useState"}')

    monkeypatch.setattr(llm, "chat", chat)
    monkeypatch.setattr(util, "gpu_lock", lambda **kw: nullcontext())
    asr.transcribe = lambda *args: Transcript(
        "use state", nbest=[("use state", -0.1), ("useState", -0.2)]
    )
    p = create_pipeline(
        PipelineOptions(
            asr="real_decoder_asr:Engine",
            decoder="rescore",
            resolver="llm",
            fusion="none",
            device="cpu",
        )
    )
    p.use_gpu_lock = False
    try:
        result = p.transcribe(audio, ctx=context)
        assert result.text == "useState"
        assert result.stage_status["decoder"] == "selected"
        assert calls == ["app", "resolver"]
        asr.transcribe = lambda *args: Transcript("use state")
        p.resolver = None
        calls.clear()
        result = p.transcribe(audio, ctx=context)
        assert result.text == "use state"
        assert result.stage_status["decoder"] == "no_alternatives"
        assert calls == []
    finally:
        p.close()


def test_actual_span_adapter_acoustic_gate_and_resolver_fallback(monkeypatch, asr, audio, context):
    import sys
    from contextlib import nullcontext
    from types import ModuleType

    from contextvoice import llm, util
    from contextvoice.app import PipelineOptions, create_pipeline
    from contextvoice.types import (
        Candidate,
        Phone,
        PhoneSeq,
        RichTranscript,
        Span,
        Term,
        Transcript,
    )

    plugin = ModuleType("real_span_asr")
    plugin.Engine = lambda: asr
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    monkeypatch.setattr(util, "gpu_lock", lambda **kw: nullcontext())
    calls = []

    def chat(messages, model, **kwargs):
        calls.append(kwargs["tag"])
        if kwargs["tag"] == "app":
            return SimpleNamespace(text='{"choices":[{"span_id":0,"candidate_id":1}]}')
        return SimpleNamespace(text="invalid offline response")

    monkeypatch.setattr(llm, "chat", chat)
    term = Term("useState", ["use state"], ipa="juzsteɪt")
    phones = PhoneSeq([Phone(s, i / 8, (i + 1) / 8, 0.95) for i, s in enumerate("juzsteɪt")])
    asr.transcribe = lambda *args: Transcript("use state")
    p = create_pipeline(
        PipelineOptions(
            asr="real_span_asr:Engine",
            decoder="decode",
            resolver="llm",
            fusion="none",
            device="cpu",
        )
    )
    p.use_gpu_lock = False
    p.fusion = lambda transcript, _, ctx: RichTranscript(
        [
            Span(
                "use state",
                0,
                1,
                [Candidate("use state", 0.5), Candidate("useState", 0.9, term=term)],
            )
        ],
        transcript,
        phones,
    )
    try:
        result = p.transcribe(audio, ctx=context)
        assert result.text == "useState"
        assert result.stage_status["decoder"] == "selected"
        assert calls == ["app", "resolver"]
        phones.phones.clear()
        calls.clear()
        result = p.transcribe(audio, ctx=context)
        assert result.text == "use state"
        assert result.stage_status["decoder"] == "abstained:no_admissible_choices"
        assert calls == ["resolver"]
    finally:
        p.close()
