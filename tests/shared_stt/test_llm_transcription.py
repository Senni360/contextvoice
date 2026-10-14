"""Real spend guard and transcription dispatch, with no network or private data."""

import base64
import io
import json
import wave

import httpx
import pytest
from filelock import FileLock

from contextvoice import llm


def messages():
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\0\0" * 16000)
    return [{"role": "user", "content": [
        {"type": "text", "text": "offline-private-marker"},
        {"type": "input_audio", "input_audio": {
            "data": base64.b64encode(output.getvalue()).decode(), "format": "wav"}},
    ]}]


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(llm, "LEDGER", tmp_path / "ledger.jsonl")
    monkeypatch.setattr(llm, "_LEDGER_LOCK", FileLock(str(tmp_path / "ledger.lock")))
    monkeypatch.setattr(llm, "OPENROUTER_BUDGET_USD", 50)
    monkeypatch.setattr(llm, "secret", lambda name: "offline-key-placeholder")
    monkeypatch.setattr(llm, "_stt_metadata", lambda model: {
        "pricing": {"prompt": "0.0001", "completion": "0"}})
    monkeypatch.setattr(httpx, "get", lambda *a, **kw: pytest.fail("unexpected network"))
    return tmp_path


def call(**kwargs):
    return llm.chat(messages(), "elevenlabs/scribe-v2", tag="shared-stt-test",
                    endpoint="audio/transcriptions", **kwargs)


def response(url, **kwargs):
    return httpx.Response(200, request=httpx.Request("POST", url), json={
        "text": "offline transcript", "usage": {"cost": 0.0001, "seconds": 1,
                                                   "untrusted": "private-response-marker"}})


def test_real_endpoint_options_and_payload_free_ledger(isolated, monkeypatch):
    captured = []

    def transport(url, **kwargs):
        captured.append((url, kwargs["json"]))
        return response(url, **kwargs)

    monkeypatch.setattr(httpx, "post", transport)
    options = {"language": "en", "provider": {"options": {
        "azure": {"phraseList": {"phrases": ["offline-keyword"]}}}}}
    result = call(transcription_options=options)
    assert result.text == "offline transcript"
    assert result.cost_usd == pytest.approx(0.0001)
    assert captured[0][0] == "https://openrouter.ai/api/v1/audio/transcriptions"
    body = captured[0][1]
    assert body["provider"] == options["provider"]
    assert "messages" not in body and "max_tokens" not in body
    recorded = llm.LEDGER.read_text()
    assert all(marker not in recorded for marker in (
        "offline-private-marker", "offline-keyword", "private-response-marker",
        "offline-key-placeholder", "input_audio"))
    assert llm.spent_usd() == pytest.approx(0.0001)


def test_caps_before_upload_and_no_audio_logged(isolated, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("cap allowed upload"))
    with pytest.raises(llm.BudgetExceeded, match="Tag"):
        call(budget_usd=0)
    assert not llm.LEDGER.exists()
    monkeypatch.setattr(llm, "OPENROUTER_BUDGET_USD", 0)
    with pytest.raises(llm.BudgetExceeded, match="OpenRouter budget"):
        call()


def test_hour_units_are_not_seconds(isolated, monkeypatch):
    monkeypatch.setattr(llm, "_stt_metadata", lambda model: {
        "pricing": {"prompt": "0.1", "completion": "0"}})
    assert llm._stt_reserve("microsoft/mai-transcribe-2", 60, 2) == pytest.approx(2 * 61 * 0.1 / 3600)
    with pytest.raises(llm.BudgetExceeded, match="billing unit"):
        llm._stt_reserve("unknown/transcribe", 60, 2)


@pytest.mark.parametrize("status", [400, 401, 402, 429, 500])
def test_http_errors_sanitized_and_reservation_policy(isolated, monkeypatch, status):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(
        status, request=httpx.Request("POST", url), text="private-provider-error"))
    with pytest.raises(RuntimeError, match=f"HTTP {status}") as caught:
        call()
    assert "private-provider-error" not in str(caught.value)
    assert (llm.spent_usd() > 0) == (status >= 500)


def test_timeout_remains_reserved(isolated, monkeypatch):
    def timeout(*args, **kwargs):
        raise httpx.ReadTimeout("private-provider-error")

    monkeypatch.setattr(httpx, "post", timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        call()
    assert llm.spent_usd() > 0
    assert "private-provider-error" not in llm.LEDGER.read_text()


@pytest.mark.parametrize("options", [
    {"prompt": "ignored"}, {"provider": {"only": ["azure"]}},
    {"language": "bad-code"}, {"response_format": "text"},
    {"provider": {"options": {"azure": {"x": float("nan")}}}},
])
def test_unsupported_options_rejected_before_dispatch(isolated, monkeypatch, options):
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("invalid options uploaded"))
    with pytest.raises(ValueError):
        call(transcription_options=options)
    assert not llm.LEDGER.exists()


def test_invalid_billing_retains_reservation(isolated, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("POST", url), json={"text": "offline", "usage": {"cost": -1}}))
    with pytest.raises(llm.BudgetExceeded, match="Invalid transcription cost"):
        call()
    assert llm.spent_usd() > 0


def test_missing_cost_is_estimate(isolated, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("POST", url), json={"text": "offline"}))
    result = call()
    assert result.cost_usd == llm.spent_usd() > 0
    assert json.loads(llm.LEDGER.read_text().splitlines()[-1])["estimated"] is True


def test_caller_owned_warm_client(isolated, monkeypatch):
    class Client:
        calls = 0

        def post(self, url, **kwargs):
            self.calls += 1
            return response(url, **kwargs)

    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("warm client bypassed"))
    client = Client()
    call(http_client=client)
    call(http_client=client)
    assert client.calls == 2


def test_stt_routing_preferences_fail_before_dispatch(isolated, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("unsupported routing uploaded"))
    with pytest.raises(ValueError, match="routing"):
        call(provider_preferences={"only": ["azure"]})
    assert not llm.LEDGER.exists()


def test_explicit_text_cache_boundary_is_accounted_without_audio():
    data = [{"role": "system", "content": [{"type": "text", "text": "offline-prefix",
                                               "cache_control": {"type": "ephemeral", "ttl": "5m"}}]}]
    accounting, seconds = llm._validated_messages(data)
    assert accounting == data and seconds == 0
    data[0]["content"][0]["cache_control"]["ttl"] = "forever"
    with pytest.raises(ValueError, match="cache_control"):
        llm._validated_messages(data)


def test_openai_chat_audio_pins_priced_endpoint_and_text_output(isolated, monkeypatch):
    prices = {"prompt": .000001, "completion": .000002, "request": 0, "audio": .000032}
    monkeypatch.setattr(llm, "_pricing", lambda model: prices)
    monkeypatch.setattr(llm, "_model_metadata", lambda model: {
        "architecture": {"input_modalities": ["text", "audio"]}})
    monkeypatch.setattr(llm, "_audio_endpoint_prices", lambda model, structured: (prices, ["openai"]))
    captured = []

    def send(url, **kwargs):
        captured.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": "offline"}, "finish_reason": "stop"}],
            "usage": {"cost": .001}})

    monkeypatch.setattr(httpx, "post", send)
    result = llm.chat(messages(), "openai/gpt-audio", tag="shared-stt-test")
    assert result.text == "offline"
    assert captured[0]["modalities"] == ["text"]
    assert captured[0]["provider"]["only"] == ["openai"]
    assert captured[0]["provider"]["allow_fallbacks"] is False
    assert "offline-private-marker" not in llm.LEDGER.read_text()


def test_unknown_chat_audio_tariff_stays_blocked(isolated, monkeypatch):
    monkeypatch.setattr(llm, "_pricing", lambda model: {
        "prompt": .000001, "completion": .000002, "request": 0, "audio": .000032})
    monkeypatch.setattr(llm, "_model_metadata", lambda model: {
        "architecture": {"input_modalities": ["text", "audio"]}})
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: pytest.fail("unknown audio uploaded"))
    with pytest.raises(llm.BudgetExceeded, match="audio pricing"):
        llm.chat(messages(), "unknown/audio", tag="shared-stt-test")


def test_pinned_fast_provider_uses_endpoint_tariff_for_cap_and_routing(isolated, monkeypatch):
    monkeypatch.setattr(llm, "_pricing", lambda model: {
        "prompt": .000000037, "completion": .00000017, "request": 0})
    selected = {"prompt": .00000035, "completion": .00000075, "request": 0}
    monkeypatch.setattr(llm, "_selected_provider_prices", lambda model, providers: selected)
    calls = []

    def send(url, **kwargs):
        calls.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": "offline"}, "finish_reason": "stop"}],
            "usage": {"cost": .001}, "provider": "Cerebras"})

    monkeypatch.setattr(httpx, "post", send)
    data = [{"role": "user", "content": "offline prefix"}]
    result = llm.chat(data, "openai/gpt-oss-120b", tag="shared-stt-test",
                      provider_preferences={"only": ["cerebras/fp16"], "allow_fallbacks": False})
    assert result.provider == "Cerebras"
    assert calls[0]["provider"]["max_price"]["prompt"] == pytest.approx(.7)
    assert calls[0]["provider"]["max_price"]["completion"] == pytest.approx(1.5)
    assert calls[0]["provider"]["only"] == ["cerebras/fp16"]


def test_provider_price_selection_reads_matching_endpoint_only(isolated, monkeypatch):
    monkeypatch.setattr(llm, "RUNS_DIR", isolated)
    metadata = {"data": {"endpoints": [
        {"tag": "cheap", "provider_name": "Cheap", "pricing": {"prompt": .00000001, "completion": .00000001}},
        {"tag": "cerebras/fp16", "provider_name": "Cerebras", "pricing": {"prompt": .00000035, "completion": .00000075}},
    ]}}
    monkeypatch.setattr(httpx, "get", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("GET", url), json=metadata))
    assert llm._selected_provider_prices("openai/gpt-oss-120b", ["cerebras/fp16"])["prompt"] == .00000035
    with pytest.raises(llm.BudgetExceeded, match="unavailable"):
        llm._selected_provider_prices("openai/gpt-oss-120b", ["unlisted"])


def test_verbose_timestamps_are_private_result_metadata_not_ledger(isolated, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("POST", url), json={
            "text": "offline", "language": "eng", "duration": 1,
            "words": [{"word": "private-word-marker", "start": 0, "end": .5,
                       "confidence": .8, "arbitrary_private": "do-not-retain"}],
            "usage": {"cost": .0001}}))
    result = call(transcription_options={"response_format": "verbose_json",
                                       "timestamp_granularities": ["word"]})
    assert result.audio_metadata["language"] == "eng"
    assert result.audio_metadata["words"][0]["confidence"] == .8
    assert "arbitrary_private" not in result.audio_metadata["words"][0]
    assert "private-word-marker" not in repr(result)
    assert "private-word-marker" not in llm.LEDGER.read_text()


def test_invalid_timestamp_array_does_not_become_fake_alignment(isolated, monkeypatch):
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("POST", url), json={"text": "offline", "usage": {"cost": .0001},
            "words": [{"word": "offline", "start": .8, "end": .2}]}))
    assert "words" not in call().audio_metadata
