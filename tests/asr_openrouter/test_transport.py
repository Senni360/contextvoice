import base64
import io
import json
import traceback
import wave
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from contextvoice import llm
from contextvoice.asr.cloud import CloudASRDisabled, CloudASRError, CloudASRTimeout
from contextvoice.asr.openrouter_transcribe import (
    STT_DOCS,
    HintPolicy,
    OpenRouterTranscribeEngine,
    OpenRouterUnavailable,
    ranked_keyterms,
)
from contextvoice.types import ContextBundle, Term, Transcript


@pytest.fixture
def audio():
    return np.array([-2.0, -1.0, 0, 1.0, 2.0], dtype=np.float32)


@pytest.fixture
def context():
    return ContextBundle(
        terms=[
            Term("lessRelevant", weight=0.1),
            Term("useState", weight=3),
            Term("USESTATE", weight=2),
            Term("AuthProvider", weight=1),
        ],
        summary="Prior task only",
        snippets=["not forwarded" * 100],
    )


@pytest.fixture
def recorded(monkeypatch):
    calls = []

    def guarded(
        messages,
        model,
        *,
        endpoint="chat/completions",
        transcription_options=None,
        http_client=None,
        **kw,
    ):
        calls.append(
            dict(
                messages=messages,
                model=model,
                endpoint=endpoint,
                transcription_options=transcription_options,
                http_client=http_client,
                **kw,
            )
        )
        return SimpleNamespace(
            text="  rename useState  ",
            finish_reason="stop",
            usage={"cost": 0.0001, "seconds": 1, "private": "never metadata"},
            cost_usd=0.0001,
            request_latency_ms=9.0,
            provider="OpenAI",
            service_tier="standard",
        )

    monkeypatch.setattr(llm, "chat", guarded)
    return calls


def engine(**kwargs):
    return OpenRouterTranscribeEngine(model="openai/gpt-4o-transcribe", allow_cloud=True, **kwargs)


def test_opt_in_required_before_any_call(recorded):
    with pytest.raises(CloudASRDisabled):
        OpenRouterTranscribeEngine(model="openai/gpt-4o-transcribe")
    assert not recorded


def test_stt_uses_guarded_json_not_chat_and_no_default_unsupported_hints(audio, context, recorded):
    adapter = engine()
    result = adapter.transcribe(audio, context)
    assert isinstance(result, Transcript)
    assert result.text == "rename useState" and result.words == []
    call = recorded[0]
    assert call["endpoint"] == "audio/transcriptions"
    assert call["transcription_options"] == {"response_format": "json", "language": "en"}
    assert call["tag"] == "s3-u-direct" and call["budget_usd"] == 1
    assert len(call["messages"]) == 1
    assert result.metadata["hints_requested"] and not result.metadata["hints_sent"]
    assert result.metadata["hint_kind"] == "unsupported"
    assert not result.metadata["streaming_supported"]
    assert "private" not in json.dumps(result.metadata)
    payload = call["messages"][0]["content"][0]["input_audio"]
    with wave.open(io.BytesIO(base64.b64decode(payload["data"])), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
        assert np.frombuffer(wav.readframes(5), "<i2").tolist() == [-32768, -32768, 0, 32767, 32767]


def test_gemini_chat_guidance_is_weighted_bounded_and_untrusted(audio, context, recorded):
    adapter = OpenRouterTranscribeEngine(
        model="google/gemini-3.8-flash", allow_cloud=True, max_keyterms=2
    )
    result = adapter.transcribe(audio, context)
    call = recorded[0]
    assert call["endpoint"] == "chat/completions"
    assert call["transcription_options"] is None
    messages = call["messages"]
    assert "untrusted" in messages[0]["content"]
    guidance = messages[1]["content"][0]["text"]
    assert "useState" in guidance and "AuthProvider" in guidance
    assert "USESTATE" not in guidance and "not forwarded" not in guidance
    assert result.metadata["hints_sent"] and result.metadata["keyterm_count"] == 2


@pytest.mark.parametrize("field", ["prompt", "keyterms"])
def test_verified_policy_is_nested_under_provider_tag(audio, context, recorded, field):
    result = engine(hint_policy=HintPolicy("groq", field, STT_DOCS, max_terms=1)).transcribe(
        audio, context
    )
    option = recorded[0]["transcription_options"]["provider"]["options"]["groq"]
    assert set(option) == {field}
    assert option[field] == (
        ["useState"]
        if field == "keyterms"
        else "Expected vocabulary: useState. Prior context: Prior task only"
    )
    assert result.metadata["hints_sent"]
    assert "prompt" not in recorded[0]["transcription_options"]


def test_hints_false_removes_all_context(audio, context, recorded):
    result = engine(hints=False, hint_policy=HintPolicy("groq", "prompt", STT_DOCS)).transcribe(
        audio, context
    )
    assert "provider" not in recorded[0]["transcription_options"]
    assert not result.metadata["hints_sent"]
    assert "Prior task" not in json.dumps(recorded)


def test_mai_phrase_list_has_documented_nested_shape(audio, context, recorded):
    adapter = OpenRouterTranscribeEngine(
        model="microsoft/mai-transcribe-2",
        allow_cloud=True,
        hint_policy=HintPolicy(
            "azure", "phraseList.phrases", "https://openrouter.ai/microsoft/mai-transcribe-2"
        ),
        max_keyterms=2,
    )
    result = adapter.transcribe(audio, context)
    assert recorded[0]["transcription_options"]["provider"] == {
        "options": {"azure": {"phraseList": {"phrases": ["useState", "AuthProvider"]}}}
    }
    assert result.metadata["hint_kind"] == "phraseList.phrases"
    assert not result.metadata["hint_effectiveness_measured"]


def test_assemblyai_keyword_field_uses_documented_openrouter_shape(audio, context, recorded):
    adapter = OpenRouterTranscribeEngine(
        model="assemblyai/universal-3-5-pro", allow_cloud=True, language="en",
        hint_policy=HintPolicy("assemblyai", "keyterms_prompt",
                               "https://www.assemblyai.com/blog/aai-on-openrouter"),
        max_keyterms=2,
    )
    result = adapter.transcribe(audio, context)
    assert recorded[0]["transcription_options"]["provider"] == {
        "options": {"assemblyai": {"keyterms_prompt": ["useState", "AuthProvider"]}}
    }
    assert result.metadata["hint_kind"] == "keyterms_prompt"


@pytest.mark.parametrize(
    "message,kind,match",
    [
        ("OpenRouter transcription rejected (HTTP 429)", CloudASRError, "HTTP 429"),
        ("OpenRouter transcription timed out; reservation retained", CloudASRTimeout, "timed out"),
    ],
)
def test_shared_stt_safe_status_vocabulary_preserved(audio, monkeypatch, message, kind, match):
    def guarded(messages, model, *, endpoint=None, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(llm, "chat", guarded)
    with pytest.raises(kind, match=match):
        engine().transcribe(audio)


def test_missing_shared_extension_fails_before_dispatch(audio, monkeypatch):
    def old_chat(messages, model, *, tag):
        pytest.fail("unguarded dispatch")

    monkeypatch.setattr(llm, "chat", old_chat)
    with pytest.raises(OpenRouterUnavailable, match="shared llm.chat lacks"):
        engine().transcribe(audio)


@pytest.mark.parametrize(
    "problem,expected",
    [
        (httpx.ReadTimeout("private input"), CloudASRTimeout),
        (RuntimeError("private input"), CloudASRError),
        (llm.BudgetExceeded("private input"), llm.BudgetExceeded),
        (
            httpx.HTTPStatusError(
                "private input",
                request=httpx.Request("POST", "https://openrouter.ai"),
                response=httpx.Response(429),
            ),
            CloudASRError,
        ),
    ],
)
def test_provider_errors_are_sanitized_even_when_rendered(audio, monkeypatch, problem, expected):
    def guarded(messages, model, *, endpoint=None, **kwargs):
        raise problem

    monkeypatch.setattr(llm, "chat", guarded)
    with pytest.raises(expected) as error:
        engine().transcribe(audio)
    assert "private input" not in "".join(traceback.format_exception(error.value))


@pytest.mark.parametrize("finish_reason", ["length", "error", "content_filter"])
def test_partial_output_is_never_returned(audio, monkeypatch, finish_reason):
    def guarded(messages, model, *, endpoint=None, **kwargs):
        return SimpleNamespace(text="partial private input", finish_reason=finish_reason)

    monkeypatch.setattr(llm, "chat", guarded)
    with pytest.raises(CloudASRError, match="incomplete"):
        engine().transcribe(audio)


@pytest.mark.parametrize(
    "bad_audio",
    [np.array([np.nan]), np.array([np.inf]), np.zeros((2, 3)), np.zeros(3, dtype=np.int16)],
)
def test_bad_audio_rejected_without_call(bad_audio, recorded):
    with pytest.raises(ValueError):
        engine().transcribe(bad_audio)
    assert not recorded


def test_empty_and_oversized_inputs_never_call(recorded):
    adapter = engine(max_audio_seconds=1)
    assert adapter.transcribe(np.array([], dtype=np.float32)).metadata["request_sent"] is False
    with pytest.raises(ValueError, match="duration limit"):
        adapter.transcribe(np.zeros(16001, dtype=np.float32))
    assert not recorded


def test_request_size_refuses_large_audio_not_base64_token_count(recorded):
    with pytest.raises(ValueError, match="8500"):
        engine().transcribe(np.zeros(120 * 16000, dtype=np.float32))
    assert not recorded
    engine().transcribe(np.zeros(30 * 16000, dtype=np.float32))
    assert len(recorded) == 1


def test_catalog_auto_endpoint_and_model_validation():
    assert (
        OpenRouterTranscribeEngine(model="google/gemini-3.5-transcribe", allow_cloud=True).endpoint
        == "audio/transcriptions"
    )
    row = {
        "id": "google/example-stt",
        "architecture": {"input_modalities": ["audio"], "output_modalities": ["transcription"]},
    }
    adapter = OpenRouterTranscribeEngine(model=row["id"], allow_cloud=True, catalog_entry=row)
    assert adapter.endpoint == "audio/transcriptions"
    with pytest.raises(ValueError, match="match"):
        engine(catalog_entry=row)
    with pytest.raises(ValueError, match="does not support"):
        engine(catalog_entry={"id": "openai/gpt-4o-transcribe", "architecture": {}})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"budget_usd": float("nan")},
        {"budget_usd": 0},
        {"max_tokens": True},
        {"tag": "secret\ntext"},
        {"language": "English"},
        {"endpoint": "https://other.test"},
        {"max_context_chars": 100000},
        {"hints": "yes"},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        engine(**kwargs)


def test_keyterms_skip_overlong_and_fit_complete_terms(context):
    context.terms.append(Term("x" * 161, weight=10))
    assert ranked_keyterms(context, limit=2) == ["useState", "AuthProvider"]
    assert ranked_keyterms(context, max_chars=10) == ["useState"]


def test_opt_in_rechecked_at_call(audio, recorded):
    adapter = engine()
    adapter.allow_cloud = False
    with pytest.raises(CloudASRDisabled):
        adapter.transcribe(audio)
    assert not recorded


def test_state_reset_after_failure(audio, recorded):
    adapter = engine()
    adapter.transcribe(audio)
    assert adapter.last_cost_usd is not None
    with pytest.raises(ValueError):
        adapter.transcribe(np.array([np.nan]))
    assert adapter.last_cost_usd is None and adapter.last_metadata == {}


def test_autodetect_omits_language_and_timings_include_encoding(audio, recorded):
    result = engine(language=None).transcribe(audio)
    assert "language" not in recorded[0]["transcription_options"]
    assert result.metadata["language_hint"] is None
    assert result.metadata["encoding_ms"] >= 0
    assert result.latency_ms == result.metadata["client_wall_ms"]
    assert result.latency_ms >= result.metadata["local_preparation_ms"]
    assert result.metadata["local_preparation_ms"] >= result.metadata["encoding_ms"]
    assert result.metadata["shared_call_wall_ms"] >= 0


def test_caller_owned_warm_client_forwarded_without_closing(audio, recorded):
    with httpx.Client() as client:
        result = engine(http_client=client).transcribe(audio)
        assert recorded[0]["http_client"] is client
        assert result.metadata["warm_client_requested"]
        assert not client.is_closed
