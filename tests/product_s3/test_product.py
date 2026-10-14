"""Synthetic integration fixtures: no private text, network, audio models or GPU."""
import io
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from contextvoice.app import pipeline as module
from contextvoice.app.pipeline import (
    CloudNotAllowed,
    ConfigurationError,
    Pipeline,
    PipelineOptions,
    create_pipeline,
)
from contextvoice.app.server import create_app
from contextvoice.cli import build_parser
from contextvoice.types import Transcript


class Engine:
    def transcribe(self, audio, ctx=None):
        return Transcript("rename use state")

    def session(self):
        from contextlib import nullcontext
        return nullcontext(self)


def resolver(rich, ctx, model):
    return "rename useState"


def fake_components(monkeypatch, *, fail_gate=False):
    original = module._symbol
    decision = {"span": {"start": 7, "end": 16, "heard": "use state", "proposed": "useState"},
                "accepted": False, "reason": "synthetic_rejection"}

    def gate(raw, proposed, ctx, acoustic=None, config=None):
        if fail_gate:
            raise RuntimeError("private provider input must not reach logs")
        assert isinstance(raw, Transcript)
        return SimpleNamespace(text=raw.text, to_dict=lambda: {"decisions": [decision]})

    def render(raw, decisions=None):
        return 'rename [[cv:{"heard":"use state","maybe":["useState"]}]]' if decisions else raw

    def symbol(targets):
        if targets == ["contextvoice.resolve.proposal_gate:gate"]:
            return gate
        if targets == ["contextvoice.resolve.agent_output:render_agent_output"]:
            return render
        return original(targets)

    monkeypatch.setattr(module, "_symbol", symbol)


def test_gate_keeps_rejected_proposals_and_raw_anchor(monkeypatch):
    fake_components(monkeypatch)
    pipeline = Pipeline(Engine(), resolver=resolver, use_gpu_lock=False, auto_context=False,
                        options=PipelineOptions(resolver="llm", proposal_gate="phonetic", output_mode="agent"))
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32))
    assert result.format("raw") == "rename use state"
    assert result.format("corrected") == "rename use state"
    assert result.text == result.format("agent") and "[[cv:" in result.text
    assert result.to_dict()["proposals"][0]["accepted"] is False
    assert result.stage_status["proposal_gate"] == "ok"


def test_gate_error_fails_closed_without_echoing_inputs(monkeypatch):
    fake_components(monkeypatch, fail_gate=True)
    pipeline = Pipeline(Engine(), resolver=resolver, use_gpu_lock=False, auto_context=False,
                        options=PipelineOptions(resolver="llm", proposal_gate="phonetic"))
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32))
    assert result.text == result.raw_text
    assert result.stage_status["proposal_gate"] == "fallback:heard"
    assert all("private provider" not in warning for warning in result.warnings)


def test_openrouter_explicit_optin_model_and_lazy_constructor(monkeypatch):
    with pytest.raises(CloudNotAllowed):
        PipelineOptions(asr="openrouter", asr_model="example/audio").validate()
    with pytest.raises(ConfigurationError):
        PipelineOptions(asr="openrouter", allow_cloud=True).validate()
    seen = []

    class Cloud(Engine):
        is_cloud = True
        def __init__(self, *, model, allow_cloud):
            seen.append((model, allow_cloud))

    monkeypatch.setattr(module, "_symbol", lambda targets: Cloud)
    pipeline = create_pipeline(PipelineOptions(asr="openrouter", asr_model="example/audio", allow_cloud=True,
                                               fusion="none", device="cpu"))
    assert seen == [] and pipeline.use_gpu_lock is False
    pipeline.transcribe(np.zeros(1600, dtype=np.float32))
    assert seen == [("example/audio", True)]


def test_direct_provider_alias_disabled_even_with_cloud_permission():
    with pytest.raises(ConfigurationError, match="Direct-provider"):
        create_pipeline(PipelineOptions(asr="openai-transcribe", allow_cloud=True))


@pytest.mark.parametrize("output", ["raw", "corrected", "agent"])
def test_http_modes_are_selectable_without_changing_engine(monkeypatch, output):
    fake_components(monkeypatch)
    pipeline = Pipeline(Engine(), resolver=resolver, use_gpu_lock=False, auto_context=False)
    body = io.BytesIO()
    sf.write(body, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    with TestClient(create_app(pipeline), base_url="http://127.0.0.1:18765") as client:
        response = client.post("/transcribe", params={"output": output}, content=body.getvalue(),
                               headers={"content-type": "audio/wav"})
        assert response.status_code == 200
        if output == "agent":
            from contextvoice.resolve.agent_output import AGENT_INSTRUCTION
            assert response.text == AGENT_INSTRUCTION + "\n\nrename use state"
        else:
            assert response.text == ("rename useState" if output == "corrected" else "rename use state")
        assert client.get("/health").json()["engines"]["allow_cloud"] is False


def test_new_modes_cli_and_conservative_defaults():
    parser = build_parser()
    args = parser.parse_args(["serve"])
    assert args.output_mode == "plain" and args.proposal_gate == "none" and not args.allow_cloud
    assert args.asr_language == "auto"
    args = parser.parse_args(["desktop", "--output", "agent", "--proposal-gate", "phonetic", "--resolver", "llm"])
    assert args.output == "agent" and args.proposal_gate == "phonetic"


def test_real_worker_gate_agent_api_preserves_rejected_rewrite():
    from contextvoice.resolve.agent_output import heard_text
    pipeline = Pipeline(Engine(), resolver=lambda **kwargs: "rename pineapple", use_gpu_lock=False,
                        auto_context=False, options=PipelineOptions(resolver="llm", proposal_gate="phonetic"))
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32))
    assert result.corrected == result.raw_text
    assert heard_text(result.agent.split("\n\n", 1)[1]) == result.raw_text
    assert any(not row["accepted"] for row in result.proposals)


def test_review_memory_records_only_explicit_server_bound_choices(tmp_path):
    from contextvoice.context.personal_memory import PersonalMemory
    from contextvoice.types import Candidate, RichTranscript, Span
    path = tmp_path / "review-memory.sqlite3"

    def fusion(transcript, phones, ctx):
        return RichTranscript([Span("rename use state", 0, 0.1,
                              [Candidate("rename use state", 1), Candidate("rename useState", .7)])], transcript)

    options = PipelineOptions(personal_memory=str(path))
    pipeline = Pipeline(Engine(), fusion=fusion, use_gpu_lock=False, auto_context=False, options=options)
    body = io.BytesIO()
    sf.write(body, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    with TestClient(create_app(pipeline), base_url="http://127.0.0.1:18765") as client:
        result = client.post("/transcribe?repo=synthetic-repo", content=body.getvalue(),
                             headers={"content-type": "audio/wav"}).json()
        memory = PersonalMemory(path)
        assert memory.stats()["events"] == 0
        payload = {"result_id": result["review_result_id"], "event_id": "synthetic-action-1",
                   "span_kind": "rich", "span_index": 0, "candidate_index": 1, "action": "accept"}
        assert client.post("/review/actions", json=payload).json()["inserted"] == 1
        assert client.post("/review/actions", json=payload).json()["duplicates"] == 1
        assert memory.lookup("rename use state", context={"repo": "synthetic-repo"})[0].intended == "rename useState"
        assert memory.lookup("rename use state", context={"repo": "other-repo"}) == []
        payload.update(action="reject", event_id="synthetic-action-2")
        assert client.post("/review/actions", json=payload).status_code == 200
        assert memory.lookup("rename use state", context={"repo": "synthetic-repo"}) == []
        payload.update(event_id="synthetic-action-3", candidate_index=55)
        assert client.post("/review/actions", json=payload).status_code == 422
        assert memory.stats()["events"] == 2


def test_memory_reject_vetoes_otherwise_accepted_gate(tmp_path):
    from contextvoice.context.personal_memory import PersonalMemory, ReviewAction
    memory = PersonalMemory(tmp_path / "reject.sqlite3")
    memory.ingest([ReviewAction("synthetic-reject", "review_panel", "reject", "use state", "useState",
                                "2026-10-14T16:00:00Z", {"repo": "fixture"})])
    pipeline = Pipeline(Engine(), resolver=resolver, use_gpu_lock=False, auto_context=False,
                        options=PipelineOptions(resolver="llm", proposal_gate="phonetic", asr_language="en",
                                                personal_memory=str(memory.path)))
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32), memory_context={"repo": "fixture"})
    assert result.text == result.raw_text
    assert result.proposals[0]["reason"] == "explicit_user_reject"


def test_incremental_routes_order_stop_and_batch_exclusion(monkeypatch):
    original = module._symbol
    class Local(Engine):
        def __init__(self, **kwargs):
            assert kwargs["language"] is None
            assert kwargs["lock_timeout"] == 30
    monkeypatch.setattr(module, "_symbol", lambda targets: Local if targets[0].endswith("WhisperEngine") else original(targets))
    pipeline = Pipeline(Engine(), use_gpu_lock=False, auto_context=False,
                        options=PipelineOptions(incremental_asr=True, device="cpu"))
    with TestClient(create_app(pipeline), base_url="http://127.0.0.1:18765") as client:
        opened = client.post("/stream/start", json={})
        assert opened.status_code == 200
        identifier = opened.json()["stream_id"]
        assert client.get("/health").json()["busy"] is True
        assert client.post("/stream/start", json={}).status_code == 409
        assert client.post(f"/stream/{identifier}/audio?sequence=1", content=np.zeros(1600, dtype='<f4').tobytes(),
                           headers={"content-type": "application/x-contextvoice-f32"}).status_code == 422
        assert client.post(f"/stream/{identifier}/audio?sequence=0", content=np.zeros(1600, dtype='<f4').tobytes(),
                           headers={"content-type": "application/x-contextvoice-f32"}).status_code == 200
        result = client.post(f"/stream/{identifier}/stop")
        assert result.status_code == 200
        assert result.json()["text"] == "rename use state"
        assert result.json()["stage_status"]["asr"] == "local_chunked"
        assert client.get("/health").json()["busy"] is False


def test_jev_requires_cloud_and_uses_uncalibrated_ask_policy(monkeypatch):
    from contextvoice.decision.contracts import Proposal
    from contextvoice.types import Candidate, RichTranscript, Span
    with pytest.raises(CloudNotAllowed):
        PipelineOptions(decision="jev").validate()
    class Backend:
        backend_id = "synthetic-typesafe"
        def propose(self, span, options, ctx):
            return Proposal(index=1, score=1.0, reason="synthetic_uncalibrated")
    original = module._symbol
    monkeypatch.setattr(module, "_symbol", lambda targets: Backend if targets == ["contextvoice.decision.typesafe:TypeSafeBackend"] else original(targets))
    pipeline = Pipeline(Engine(), fusion=lambda t, p, c: RichTranscript([Span(t.text, 0, .1,
                        [Candidate(t.text, 1), Candidate("rename useState", .8)])], t), use_gpu_lock=False,
                        auto_context=False, options=PipelineOptions(decision="jev", allow_cloud=True))
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32))
    assert result.text == "rename use state" and result.decisions[0]["action"] == "ask"


def test_all_cloud_asr_with_cloud_text_correction_bypass_gpu(monkeypatch):
    class Cloud(Engine):
        is_cloud = True
        def __init__(self, **kwargs):
            assert kwargs["language"] is None and kwargs["allow_cloud"] is True
    original = module._symbol
    monkeypatch.setattr(module, "_symbol", lambda targets: Cloud if targets[0].endswith(("OpenRouterTranscribeEngine", "CloudChunkEngine")) else original(targets))
    for choice in ("openrouter", "cloud-chunks"):
        pipeline = create_pipeline(PipelineOptions(asr=choice, asr_model="example/audio", allow_cloud=True,
                                                   resolver="generative", model="example/text", fusion="none"))
        assert pipeline.use_gpu_lock is False


def test_acoustic_forwards_language_and_batches_exact_proposals(monkeypatch):
    calls = []
    original = module._symbol
    def make(audio, raw, owner, *, spans, config, language):
        calls.append((language, len(spans)))
        return lambda span: {"accepted": False, "measured": True}
    def symbol(targets):
        if targets == ["contextvoice.acoustic_verify.proposal_bridge:make_proposal_callback"]:
            return make
        return original(targets)
    monkeypatch.setattr(module, "_symbol", symbol)
    pipeline = Pipeline(Engine(), resolver=resolver, use_gpu_lock=False, auto_context=False,
                        options=PipelineOptions(resolver="llm", proposal_gate="acoustic", asr_language="nl"))
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32))
    assert calls == [("nl", 1)] and result.stage_status["proposal_gate"] == "ok"


def test_failed_http_stream_start_closes_owned_resolver_and_sanitizes_503(monkeypatch):
    from contextvoice.app import product_stream, streaming
    from contextvoice.resolve import incremental
    closed = []
    class Resolver:
        def __init__(self, *args, **kwargs):
            pass
        def close(self):
            closed.append("resolver")
    def failure(*args, **kwargs):
        raise RuntimeError("private input must never be echoed")
    monkeypatch.setattr(incremental, "IncrementalResolver", Resolver)
    monkeypatch.setattr(streaming, "StreamingSession", failure)
    options = PipelineOptions(device="cpu", incremental_asr=True, resolver="incremental", model="example/text", allow_cloud=True)
    monkeypatch.setattr(product_stream, "create_pipeline", lambda options: Pipeline(Engine(), options=options, use_gpu_lock=False, auto_context=False))
    pipeline = Pipeline(Engine(), options=options, use_gpu_lock=False, auto_context=False)
    with TestClient(create_app(pipeline), base_url="http://127.0.0.1:18765") as client:
        result = client.post("/stream/start", json={})
        assert result.status_code == 503 and "private input" not in result.text
        assert closed == ["resolver"] and client.get("/health").json()["busy"] is False


def test_reaper_never_closes_correction_client_before_native_worker_drains():
    import asyncio

    from contextvoice.app.product_stream import StreamManager
    closed = []
    session = SimpleNamespace(wait_closed=lambda timeout: False)
    pipeline = Pipeline(Engine(), use_gpu_lock=False, auto_context=False)
    manager = StreamManager(pipeline, asyncio.Lock(), 30, None)
    manager.current = {"session": session, "owner": None,
                       "correction": SimpleNamespace(resolver=SimpleNamespace(close=lambda: closed.append(True)))}
    asyncio.run(manager.reap())
    assert closed == []
    session.wait_closed = lambda timeout: True
    asyncio.run(manager.reap())
    assert closed == [True] and manager.current is None
