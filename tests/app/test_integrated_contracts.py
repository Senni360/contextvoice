"""Check real merged component APIs using only injected CPU backends."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from contextvoice.app.pipeline import Pipeline


def test_hybrid_receives_routing_context_without_local_hints_or_outer_gpu_lock(audio):
    from contextvoice.app import PipelineOptions
    from contextvoice.asr.hybrid import HybridEngine
    from contextvoice.types import ContextBundle, Term, Transcript, WordHyp

    calls = []

    class Local:
        def transcribe(self, samples, ctx):
            calls.append(("local", ctx))
            return Transcript("clank", words=[WordHyp("clank", 0, 0.1, 0.1)])

    class Cloud:
        def transcribe(self, samples, ctx):
            calls.append(("cloud", ctx))
            return Transcript("Clang")

    ctx = ContextBundle(terms=[Term("Clang")])
    engine = HybridEngine(Local(), Cloud(), allow_cloud=True)
    options = PipelineOptions(asr="hybrid", allow_cloud=True, asr_hints=False, fusion="none")
    pipeline = Pipeline(engine, options=options, use_gpu_lock=True)
    assert not pipeline.use_gpu_lock
    result = pipeline.transcribe(audio, ctx=ctx)
    assert result.text == "Clang" and result.stage_status["asr_hints"] == "routing_only"
    assert result.stage_status["hybrid_cloud"] == "ok"
    assert calls == [("local", None), ("cloud", ctx)]


def test_hybrid_requires_cloud_opt_in_and_rejects_retained_cuda_sessions():
    from contextvoice.app import PipelineOptions
    from contextvoice.app.pipeline import CloudNotAllowed, PipelineError

    with pytest.raises(CloudNotAllowed):
        PipelineOptions(asr="hybrid").validate()
    with pytest.raises(PipelineError):
        PipelineOptions(asr="hybrid", allow_cloud=True, keep_model_loaded=True).validate()


def test_opt_in_acoustic_result_retains_heard_and_exposes_nonprobabilistic_review(audio, monkeypatch):
    from contextlib import contextmanager

    from fastapi.testclient import TestClient

    from contextvoice.acoustic_verify import stage
    from contextvoice.acoustic_verify.policy import VerifiedSpan
    from contextvoice.acoustic_verify.stage import VerificationResult
    from contextvoice.app import PipelineOptions
    from contextvoice.app.server import create_app
    from contextvoice.types import ContextBundle, Term, Transcript

    class Local:
        def transcribe(self, audio, ctx):
            return Transcript("night")

        @contextmanager
        def session(self):
            yield self

    span = VerifiedSpan(0, 5, "night", "NITE", "candidate", -1)
    monkeypatch.setattr(stage, "verify_local", lambda *a, **k: VerificationResult(
        "NITE", "applied", (span,), {"total": 1}
    ))
    pipeline = Pipeline(Local(), options=PipelineOptions(acoustic_verify=True, fusion="none"),
                        use_gpu_lock=False)
    result = pipeline.transcribe(audio, ctx=ContextBundle(terms=[Term("NITE")]))
    payload = result.to_dict()
    assert result.text == "NITE" and payload["plain"] == "night"
    assert payload["decisions"][0]["heard"] == "night"
    assert payload["decisions"][0]["choice"] == "NITE"
    assert payload["decisions"][0]["probability"] is None
    assert payload["stage_status"]["acoustic_verify"] == "applied"
    with TestClient(create_app(pipeline)) as client:
        assert client.get("/health").json()["engines"]["acoustic_verify"] is True


def test_acoustic_opt_in_cannot_override_calibrated_abstention():
    from contextvoice.app import PipelineOptions
    from contextvoice.app.pipeline import ConfigurationError

    with pytest.raises(ConfigurationError):
        PipelineOptions(acoustic_verify=True, decision="heard-first").validate()


@pytest.mark.parametrize("mode", ["full", "spans"])
def test_generative_stage_receives_original_asr_and_explicit_cloud_permission(audio, asr, context, monkeypatch, mode):
    from contextlib import contextmanager

    from contextvoice import util
    from contextvoice.app import PipelineOptions
    from contextvoice.app.pipeline import CloudNotAllowed, _GenerativeStage
    from contextvoice.resolve.generative import GenerativeResolver, GenerativeResult

    with pytest.raises(CloudNotAllowed):
        PipelineOptions(resolver="generative", model="openai/gpt-6.1-sol").validate()
    with pytest.raises(ValueError, match="generative span mode"):
        PipelineOptions(generative_mode="spans").validate()
    seen = []
    lease = []

    @contextmanager
    def gpu_lease():
        lease.append("held")
        try:
            yield
        finally:
            lease.clear()

    monkeypatch.setattr(util, "gpu_lock", gpu_lease)

    def resolve(self, transcript, ctx):
        assert not lease, "cloud text correction must run after the foreground GPU lease"
        assert self.config.mode == mode
        seen.append((transcript.text, ctx, self.config.model, self.config.tag))
        return GenerativeResult("rename useState", transcript.text, "ok")

    monkeypatch.setattr(GenerativeResolver, "resolve", resolve)
    options = PipelineOptions(resolver="generative", generative_mode=mode, model="openai/gpt-6.1-sol",
                              allow_cloud=True, fusion="none")
    pipeline = Pipeline(asr, resolver=_GenerativeStage(options), options=options, use_gpu_lock=True)
    result = pipeline.transcribe(audio, ctx=context)
    assert result.text == "rename useState" and result.stage_status["resolver"] == "ok"
    assert seen == [("rename use state", context, "openai/gpt-6.1-sol", "app-generative")]
    assert result.decisions == [{
        "backend": "generative", "experimental": True, "span_index": None,
        "start_char": 7, "end_char": 16, "output_start_char": 7, "output_end_char": 15,
        "heard": "use state", "choice": "useState", "selected": "useState",
        "candidate": "useState", "action": "suggest", "probability": None,
        "reason": "generative_rewrite",
    }]


def test_fast_audio_cli_factory_uses_dev_frozen_speed_option_without_request():
    from contextvoice.app import PipelineOptions
    from contextvoice.app.pipeline import CloudNotAllowed, create_pipeline

    with pytest.raises(CloudNotAllowed):
        PipelineOptions(asr="gemini-lite").validate()
    pipeline = create_pipeline(PipelineOptions(asr="gemini-lite", allow_cloud=True))
    try:
        assert pipeline.asr.is_cloud and not pipeline.use_gpu_lock
        assert pipeline.asr._get().model == "google/gemini-3.1-flash-lite-preview"
        assert pipeline.asr._get().max_context_terms == 16
    finally:
        pipeline.close()


@pytest.mark.parametrize("hints", [False, True])
def test_real_collector_and_whisper_contract_without_model_or_network(tmp_path, audio, hints):
    from contextvoice.app import PipelineOptions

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
    pipeline = Pipeline(engine, options=PipelineOptions(asr_hints=hints), use_gpu_lock=False)
    try:
        result = pipeline.transcribe(audio, repo=tmp_path)
        assert result.text == "rename useState"
        assert "useState" in {term.text for term in result.context.terms}
        if hints:
            assert "useState" in calls[0]["hotwords"]
            assert "useState" in calls[0]["initial_prompt"]
        else:
            assert calls[0]["hotwords"] is None
            assert calls[0]["initial_prompt"] is None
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
        assert result.rich.plain() == "rename use state"
        # The resolver cannot append an unoffered word; retain the heard-first fallback.
        assert result.text == "rename use state"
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


def test_public_decode_delegate_receives_lossless_rich(asr, audio, context):
    from contextvoice.decoder import decode
    from contextvoice.fusion.result import FusedTranscript
    from contextvoice.types import Candidate, RichTranscript, Span, Transcript

    source = Transcript('  "use state"!\n')
    rich = FusedTranscript([Span(source.text, 0, 1, [Candidate(source.text, 1)])], source)
    seen = []

    def decoder(transcript, phones, ctx, model):
        seen.append(transcript)
        assert isinstance(transcript, RichTranscript)
        return decode(
            transcript,
            phones,
            ctx,
            model=model,
            chat_fn=lambda *a, **k: pytest.fail("unnecessary LLM call"),
        )

    asr.transcribe = lambda *args: source
    result = Pipeline(
        asr, fusion=lambda *args: rich, decoder=decoder, use_gpu_lock=False
    ).transcribe(audio, ctx=context)
    assert seen == [rich]
    assert result.text == source.text
    assert isinstance(result.rich, FusedTranscript)


@pytest.mark.parametrize(
    "target", ["contextvoice.decoder:decode", "contextvoice.decoder.api:decode"]
)
def test_public_decode_plugin_filters_pipeline_metadata(monkeypatch, asr, audio, context, target):
    import sys
    from types import ModuleType

    from contextvoice import llm
    from contextvoice.app import PipelineOptions, create_pipeline
    from contextvoice.fusion.result import FusedTranscript
    from contextvoice.types import Candidate, Span, Transcript

    plugin = ModuleType("public_decode_asr")
    plugin.Engine = lambda: asr
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    monkeypatch.setattr(llm, "chat", lambda *a, **k: pytest.fail("unnecessary LLM call"))
    source = Transcript('  "use state"!\n')
    asr.transcribe = lambda *args: source
    rich = FusedTranscript([Span(source.text, 0, 1, [Candidate(source.text, 1)])], source)
    p = create_pipeline(
        PipelineOptions(asr="public_decode_asr:Engine", decoder=target, fusion="none", device="cpu")
    )
    p.use_gpu_lock = False
    p.fusion = lambda *args: rich
    try:
        result = p.transcribe(audio, ctx=context)
        assert result.text == source.text
        assert isinstance(result.rich, FusedTranscript)
    finally:
        p.close()


@pytest.mark.parametrize(
    "target", ["contextvoice.decoder:rescore", "contextvoice.decoder.api:rescore"]
)
def test_public_rescore_plugin_retains_transcript_and_precedes_fusion(
    monkeypatch, asr, audio, context, target
):
    import sys
    from types import ModuleType

    from contextvoice import llm
    from contextvoice.app import PipelineOptions, create_pipeline
    from contextvoice.types import Candidate, RichTranscript, Span, Transcript

    plugin = ModuleType("public_rescore_asr")
    plugin.Engine = lambda: asr
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    calls = []

    def chat(messages, **kwargs):
        calls.append(kwargs["tag"])
        return SimpleNamespace(text='{"scores":[{"id":0,"score":0},{"id":1,"score":1}]}')

    monkeypatch.setattr(llm, "chat", chat)
    asr.transcribe = lambda *args: Transcript(
        "use state", nbest=[("use state", -0.1), ("useState", -0.2)]
    )
    p = create_pipeline(
        PipelineOptions(
            asr="public_rescore_asr:Engine", decoder=target, fusion="none", device="cpu"
        )
    )
    p.use_gpu_lock = False

    def fusion(transcript, phones, ctx):
        assert isinstance(transcript, Transcript)
        assert transcript.text == "useState"
        return RichTranscript(
            [Span(transcript.text, 0, 1, [Candidate(transcript.text, 1)])], transcript
        )

    p.fusion = fusion
    try:
        assert p.transcribe(audio, ctx=context).text == "useState"
        assert calls == ["app"]
    finally:
        p.close()


@pytest.mark.parametrize("kind", ["decode", "rescore"])
def test_direct_public_callable_filters_options_and_chooses_input(
    monkeypatch, asr, audio, context, kind
):
    from contextvoice import decoder, llm
    from contextvoice.fusion.result import FusedTranscript
    from contextvoice.types import Candidate, Span, Transcript

    source = Transcript(
        '  "use state"!\n', nbest=[('  "use state"!\n', -0.1), ('  "useState"!\n', -0.2)]
    )
    asr.transcribe = lambda *args: source
    calls = []

    def chat(messages, **kwargs):
        calls.append(kwargs["tag"])
        return SimpleNamespace(text='{"scores":[{"id":0,"score":0},{"id":1,"score":1}]}')

    monkeypatch.setattr(llm, "chat", chat)

    def fusion(transcript, phones, ctx):
        assert isinstance(transcript, Transcript)
        expected = source.text if kind == "decode" else '  "useState"!\n'
        assert transcript.text == expected
        return FusedTranscript([Span(expected, 0, 1, [Candidate(expected, 1)])], transcript)

    p = Pipeline(asr, decoder=getattr(decoder, kind), fusion=fusion, use_gpu_lock=False)
    result = p.transcribe(audio, ctx=context)
    assert result.text == (source.text if kind == "decode" else '  "useState"!\n')
    assert calls == ([] if kind == "decode" else ["app"])


def test_public_decode_preserves_rich_phone_evidence(monkeypatch, asr, audio, context):
    import sys
    from types import ModuleType

    from contextvoice import llm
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

    plugin = ModuleType("public_phone_asr")
    plugin.Engine = lambda: asr
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    source = Transcript("use state")
    asr.transcribe = lambda *args: source
    term = Term("useState", ["use state"], ipa="juzsteɪt")
    # Authored fixture phones test routing, not recognized acoustic accuracy.
    phones = PhoneSeq([Phone(s, i / 8, (i + 1) / 8, 0.95) for i, s in enumerate("juzsteɪt")])
    rich = RichTranscript(
        [
            Span(
                "use state",
                0,
                1,
                [Candidate("use state", 0.5), Candidate("useState", 0.9, term=term)],
            )
        ],
        source,
        phones,
    )
    calls = []

    def chat(messages, **kwargs):
        calls.append(kwargs["tag"])
        return SimpleNamespace(text='{"choices":[{"span_id":0,"candidate_id":1}]}')

    monkeypatch.setattr(llm, "chat", chat)
    p = create_pipeline(
        PipelineOptions(
            asr="public_phone_asr:Engine",
            decoder="contextvoice.decoder:decode",
            fusion="none",
            device="cpu",
        )
    )
    p.use_gpu_lock = False
    p.fusion = lambda *args: rich
    try:
        assert p.transcribe(audio, ctx=context).text == "useState"
        assert calls == ["app"]
        assert rich.phones is phones
    finally:
        p.close()
