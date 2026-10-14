"""Eager startup, live-context reuse and delayed cloud wiring without GPU/network."""

import asyncio
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import pytest
from filelock import FileLock, Timeout

from contextvoice.app.context_cache import ContextCache
from contextvoice.app.pipeline import (
    CloudNotAllowed,
    Pipeline,
    PipelineError,
    PipelineOptions,
    create_pipeline,
)
from contextvoice.app.worker import PipelineWorker
from contextvoice.asr._common import LazyEngine
from contextvoice.types import ContextBundle, Term, Transcript


@pytest.fixture
def startup(monkeypatch, tmp_path):
    from contextvoice import util

    lock = FileLock(str(tmp_path / "gpu.lock"))
    events = []

    @contextmanager
    def gpu_lock(timeout=-1):
        with lock.acquire(timeout=timeout):
            yield

    monkeypatch.setattr(util, "gpu_lock", gpu_lock)

    class Engine(LazyEngine):
        fail = False

        def __init__(self):
            super().__init__("cuda", 0)

        def _load_backend(self):
            events.append(("load", threading.get_ident()))
            return object()

        def _release(self):
            assert lock.is_locked
            events.append(("release", threading.get_ident()))
            super()._release()

        def transcribe(self, audio, ctx=None):
            with self._call():
                self._ensure_backend()
                events.append(("infer", threading.get_ident()))
                if self.fail:
                    raise RuntimeError("probe failed")
                return Transcript("discarded probe")

    engine = Engine()
    pipeline = Pipeline(
        engine,
        options=PipelineOptions(keep_model_loaded=True),
        collector=lambda **kw: ContextBundle([Term("useState")]),
    )
    return engine, pipeline, events, lock


def test_eager_warmup_retains_on_owner_thread_and_can_yield_gpu(startup):
    engine, pipeline, events, lock = startup
    worker = PipelineWorker(pipeline)
    try:
        result = worker.warmup()
        assert result["retained"] and result["terms"] == 1
        assert result["probe"] == "silence" and result["context_status"] == "miss"
        assert all(t >= 0 for t in result["timings_ms"].values())
        assert engine.loaded and worker.residency["session_active"]
        with pytest.raises(Timeout), FileLock(lock.lock_file).acquire(timeout=0):
            pass
        assert worker.call("transcribe", np.zeros(1000, dtype=np.float32)).text == "discarded probe"
        assert sum(name == "load" for name, _ in events) == 1
        worker.release_model()
        assert not engine.loaded and not worker.residency["session_active"]
        with FileLock(lock.lock_file).acquire(timeout=0):
            pass
        worker.warmup()
        assert sum(name == "load" for name, _ in events) == 2
    finally:
        worker.close()
    assert not engine.loaded
    assert len({tid for _, tid in events}) == 1
    assert events[0][1] != threading.get_ident()


def test_warmup_failure_releases_and_retry_recovers(startup):
    engine, pipeline, _, _ = startup
    worker = PipelineWorker(pipeline)
    try:
        engine.fail = True
        with pytest.raises(RuntimeError, match="probe failed"):
            worker.warmup()
        assert not engine.loaded and worker.residency["state"] == "idle"
        engine.fail = False
        assert asyncio.run(worker.awarmup())["retained"]
    finally:
        worker.close()


def test_direct_warmup_does_not_claim_residency_or_call_llm(startup):
    engine, pipeline, _, _ = startup
    pipeline.decoder = pipeline.resolver = lambda **kw: pytest.fail("warmup cannot call LLM")
    assert not pipeline.warmup()["retained"]
    assert not engine.loaded
    with pytest.raises(PipelineError):
        pipeline.warmup(audio=np.array([float("nan")], dtype=np.float32))
    assert not engine.loaded


def test_live_revision_dependencies_incremental_and_forced_refresh(asr, tmp_path):
    file = tmp_path / "recent.py"
    file.write_text("first")
    calls = []

    class Collector:
        def __call__(self, **inputs):
            calls.append("full")
            return ContextBundle([Term("full")])

        def incremental(self, previous, **inputs):
            calls.append("delta")
            previous.terms.append(Term(str(inputs["context_revision"])))
            return previous

    pipeline = Pipeline(asr, collector=Collector(), use_gpu_lock=False)
    inputs = {"context_files": [file], "context_revision": 1}
    assert pipeline.prepare_context(**inputs)[1] == "miss"
    assert pipeline.prepare_context(**inputs)[1] == "hit"
    inputs["context_revision"] = 2
    result, status = pipeline.prepare_context(**inputs)
    assert status == "update" and [t.text for t in result.terms] == ["full", "2"]
    file.write_text("longer edit")
    assert pipeline.prepare_context(**inputs)[1] == "update"
    assert pipeline.prepare_context(**inputs, refresh=True)[1] == "refresh"
    assert calls == ["full", "delta", "delta", "full"]


def test_parsed_chat_mutation_and_expiry_are_detected(asr):
    chat = [{"role": "user", "content": "first"}]
    pipeline = Pipeline(
        asr, collector=lambda chat: ContextBundle(summary=chat[0]["content"]), use_gpu_lock=False
    )
    assert pipeline.prepare_context(chat=chat)[0].summary == "first"
    assert pipeline.prepare_context(chat=chat)[1] == "hit"
    chat[0]["content"] = "second"
    assert pipeline.prepare_context(chat=chat)[0].summary == "second"


def test_query_changes_rank_without_recollection_and_never_cross_repos(asr):
    collected, ranked = [], []

    def collector(repo):
        collected.append(repo)
        return ContextBundle([Term(str(repo))])

    def rank(ctx, query, top_k):
        ranked.append(query)
        ctx.summary = query
        return ctx

    pipeline = Pipeline(asr, collector=collector, context_ranker=rank, use_gpu_lock=False)
    for repo, query in [
        ("a", "first"),
        ("a", "first"),
        ("a", "second"),
        ("b", "second"),
        ("a", "second"),
    ]:
        ctx, _ = pipeline.prepare_context(repo=repo, context_query=query)
        assert ctx.terms[0].text == repo and ctx.summary == query
        ctx.terms[0].text = "poison"
    assert collected == ["a", "b"]
    assert ranked == ["first", "second", "second"]
    pipeline.clear_context()
    assert not pipeline._rank_cache.entries


def test_failed_incremental_update_cannot_revive_stale_data():
    cache = ContextCache()
    collect = lambda: ContextBundle(summary="old")
    cache.get(collect, collect, revision=1)
    with pytest.raises(TypeError):
        cache.get(collect, collect, revision=2, update=lambda previous: "invalid")
    assert not cache.entries


@pytest.mark.parametrize("choice", ["gemini-audio", "openai-transcribe"])
def test_cloud_choices_require_optin_and_reject_warm_mode(choice):
    with pytest.raises(CloudNotAllowed):
        create_pipeline(PipelineOptions(asr=choice))
    with pytest.raises(PipelineError, match="warm-model"):
        create_pipeline(PipelineOptions(asr=choice, allow_cloud=True, keep_model_loaded=True))


@pytest.mark.parametrize(
    "choice,model",
    [
        ("gemini-audio", "ollama/qwen2.5:3b"),
        ("gemini-audio", "google/gemini-example"),
        ("openrouter", "ollama/qwen2.5:3b"),
    ],
)
def test_cloud_delayed_import_defaults_and_gpu_bypass(monkeypatch, choice, model):
    calls = []
    module = ModuleType("contextvoice.asr.openrouter_transcribe" if choice == "openrouter" else "contextvoice.asr.cloud")

    class Cloud:
        is_cloud = True
        supports_context = True

        def __init__(self, model="default", *, allow_cloud=False):
            assert allow_cloud is True
            calls.append(model)

        def transcribe(self, audio, ctx=None):
            return Transcript("offline cloud")

    module.GeminiAudioEngine = module.OpenRouterTranscribeEngine = Cloud
    monkeypatch.setitem(sys.modules, module.__name__, module)
    from contextvoice import util

    monkeypatch.setattr(util, "gpu_lock", lambda **kw: pytest.fail("cloud-only GPU lock"))
    asr_model = "openai/gpt-transcribe" if choice == "openrouter" else None
    pipeline = create_pipeline(PipelineOptions(asr=choice, model=model, asr_model=asr_model, allow_cloud=True))
    assert not calls and not pipeline.use_gpu_lock
    assert pipeline.transcribe(np.zeros(1000, dtype=np.float32)).text == "offline cloud"
    assert calls == [
        asr_model if choice == "openrouter" else model if model.startswith("google/") else "default"
    ]
    with pytest.raises(PipelineError, match="warmup"):
        pipeline.warmup()
    pipeline.close()
    with pytest.raises(CloudNotAllowed):
        Pipeline(Cloud(allow_cloud=True))


def test_cloud_with_local_phonetic_preserves_gpu_guard():
    class Cloud:
        is_cloud = True

    assert Pipeline(
        Cloud(), phonetic=object(), options=PipelineOptions(allow_cloud=True)
    ).use_gpu_lock


@pytest.fixture
def decision_module(monkeypatch):
    from contextvoice.types import Candidate, RichTranscript, Span

    module = ModuleType("contextvoice.decision")
    calls = []

    @dataclass
    class Decision:
        choice: str
        p: float | None = None
        action: str = "ask"
        suggested: str = "Claude"
        calibration_id: str | None = None
        backend: str = "offline-test"
        reason: str = "uncalibrated"

    @dataclass
    class Thresholds:
        substitute_p: float = 0.98
        auto_substitute: bool = True
        show_uncalibrated: bool = False

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    def apply(rich, ctx, *, decider, decisions):
        calls.append("apply")
        decisions.append(Decision(rich.spans[0].heard))
        return RichTranscript(
            [Span(rich.spans[0].heard, 0, 1, [Candidate(rich.spans[0].heard, 0.2)])], rich.base
        )

    module.heard_first = module.trained = module.llm = module.Decider = factory
    module.Thresholds = Thresholds
    module.apply_decisions = apply
    monkeypatch.setitem(sys.modules, module.__name__, module)
    typesafe = ModuleType("contextvoice.decision.typesafe")
    typesafe.TypeSafeBackend = factory
    monkeypatch.setitem(sys.modules, typesafe.__name__, typesafe)
    return calls


@pytest.mark.parametrize("mode", ["heard-first", "trained", "llm", "jev"])
def test_decision_is_lazy_loaded_once_after_decoder_and_serializes_metadata(
    asr, audio, tmp_path, decision_module, mode
):
    from contextvoice.types import Candidate, RichTranscript, Span

    options = PipelineOptions(
        decision=mode,
        decision_model=str(tmp_path / "model.json"),
        model="cloud/test",
        allow_cloud=True,
    )

    def decoder(rich, ctx, model):
        decision_module.append("decode")
        return RichTranscript([Span("cloud", 0, 1, [Candidate("Claude", 0.9)])], rich.base)

    pipeline = Pipeline(asr, decoder=decoder, options=options, use_gpu_lock=False)
    assert not decision_module
    for _ in range(2):
        result = pipeline.transcribe(audio)
        assert result.text == "cloud"
        assert "decision" in result.timings_ms
        assert result.stage_status["decision"] == mode
        assert result.to_dict()["decisions"] == [
            {
                "choice": "cloud",
                "p": None,
                "action": "ask",
                "suggested": "Claude",
                "calibration_id": None,
                "backend": "offline-test",
                "reason": "uncalibrated",
            }
        ]
    factories = [c for c in decision_module if isinstance(c, tuple)]
    assert len(factories) == (2 if mode == "jev" else 1)
    if mode == "trained":
        assert factories[0][0] == (str(tmp_path / "model.json"),)
        assert factories[0][1]["thresholds"].substitute_p == 0.98
    if mode == "llm":
        assert factories[0][0] == ("cloud/test",)
    if mode == "jev":
        assert factories[1][1]["thresholds"].auto_substitute is False
        assert factories[1][1]["thresholds"].show_uncalibrated is True
    assert decision_module.index("decode") < decision_module.index("apply")
    pipeline.close()
    assert pipeline._decision.decider is None


def test_decision_validation_blocks_missing_model_cloud_and_resolver(asr):
    with pytest.raises(PipelineError, match="decision_model"):
        Pipeline(asr, options=PipelineOptions(decision="trained"))
    with pytest.raises(CloudNotAllowed):
        Pipeline(asr, options=PipelineOptions(decision="llm", model="cloud/test"))
    with pytest.raises(PipelineError, match="options.model"):
        Pipeline(asr, options=PipelineOptions(decision="llm", allow_cloud=True))
    with pytest.raises(PipelineError, match="override"):
        Pipeline(asr, options=PipelineOptions(decision="heard-first", resolver="llm"))
    with pytest.raises(PipelineError, match="override"):
        Pipeline(
            asr, resolver=lambda **kw: "override", options=PipelineOptions(decision="heard-first")
        )


def test_default_decision_path_does_not_import_new_package(asr, audio, monkeypatch):
    import contextvoice.app.pipeline as pipeline_module

    original = pipeline_module._symbol

    def symbol(targets):
        assert not any("contextvoice.decision" in t for t in targets)
        return original(targets)

    monkeypatch.setattr(pipeline_module, "_symbol", symbol)
    assert Pipeline(asr, use_gpu_lock=False).transcribe(audio).decisions == []
