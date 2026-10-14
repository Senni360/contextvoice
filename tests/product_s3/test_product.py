"""Synthetic integration fixtures: no private text, network, audio models or GPU."""
from types import SimpleNamespace
import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from contextvoice.app import pipeline as module
from contextvoice.app.pipeline import CloudNotAllowed, ConfigurationError, Pipeline, PipelineOptions, create_pipeline
from contextvoice.app.server import create_app
from contextvoice.cli import build_parser
from contextvoice.types import ContextBundle, Transcript


class Engine:
    def transcribe(self, audio, ctx=None):
        return Transcript("rename use state")


def resolver(rich, ctx, model):
    return "rename useState"


def fake_components(monkeypatch, *, fail_gate=False):
    original = module._symbol
    decision = {"span": {"start": 7, "end": 16, "heard": "use state", "proposed": "useState"},
                "accepted": False, "reason": "synthetic_rejection"}

    def gate(raw, proposed, ctx, acoustic=None):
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
        assert response.text == ("rename useState" if output == "corrected" else "rename use state")
        assert client.get("/health").json()["engines"]["allow_cloud"] is False


def test_new_modes_cli_and_conservative_defaults():
    parser = build_parser()
    args = parser.parse_args(["serve"])
    assert args.output_mode == "plain" and args.proposal_gate == "none" and not args.allow_cloud
    args = parser.parse_args(["desktop", "--output", "agent", "--proposal-gate", "phonetic", "--resolver", "llm"])
    assert args.output == "agent" and args.proposal_gate == "phonetic"
