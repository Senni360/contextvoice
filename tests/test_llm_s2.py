"""Focused request, audio accounting and reservation regressions; no network/GPU."""

import base64
import io
import json
import wave
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from filelock import FileLock

from contextvoice import llm

SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}},
          "required": ["text"], "additionalProperties": False}


def wav_part(seconds=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as handle:
        handle.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        handle.writeframes(b"\0\0" * int(16000 * seconds))
    return {"type": "input_audio", "input_audio": {
        "format": "wav", "data": base64.b64encode(stream.getvalue()).decode()}}


@pytest.fixture
def paid(monkeypatch, tmp_path):
    monkeypatch.setattr(llm, "LEDGER", tmp_path / "spend.jsonl")
    monkeypatch.setattr(llm, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(llm, "_LEDGER_LOCK", FileLock(str(tmp_path / "spend.lock")))
    monkeypatch.setattr(llm, "secret", lambda _: "synthetic-key")
    monkeypatch.setattr(llm, "OPENROUTER_BUDGET_USD", 20)
    monkeypatch.setattr(llm, "_pricing", lambda _: {
        "prompt": 1e-7, "completion": 5e-7, "request": 0, "audio": 5e-7})
    monkeypatch.setattr(llm, "_model_metadata", lambda _: {
        "architecture": {"input_modalities": ["text", "audio"]}})
    monkeypatch.setattr(llm, "_audio_endpoint_prices", lambda *a: (
        {"prompt": 1e-7, "completion": 5e-7, "request": 0, "audio": 5e-7}, ["google-ai-studio"]))
    bodies = []

    def post(url, **kwargs):
        bodies.append(kwargs["json"])
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "usage": {"cost": .0001, "prompt_tokens": 50, "raw_input": "private"},
            "message": {"content": '{"text":"ok"}'},
            "choices": [{"message": {"content": '{"text":"ok"}'}, "finish_reason": "stop"}]})

    monkeypatch.setattr(llm.httpx, "post", post)
    return bodies


def invoke(messages=None, **kwargs):
    return llm.chat(messages or [{"role": "user", "content": "Return JSON"}],
                    "google/gemini-test", tag="s2-models", max_tokens=256, **kwargs)


def test_pending_provider_releases_ledger_but_reservation_enforces_cap(paid, monkeypatch):
    entered, release = Event(), Event()
    original_post = llm.httpx.post

    def pending(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original_post(*args, **kwargs)

    monkeypatch.setattr(llm.httpx, "post", pending)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(invoke, budget_usd=0.001)
        try:
            assert entered.wait(2)
            # This read must finish while inference is still pending.
            reserved = pool.submit(llm.spent_usd).result(timeout=2)
            assert 0 < reserved < 0.001
            # Atomic admission includes the first outstanding reservation.
            with pytest.raises(llm.BudgetExceeded):
                pool.submit(invoke, budget_usd=reserved * 1.5).result(timeout=2)
        finally:
            release.set()
        first.result(timeout=2)
    rows = [json.loads(line) for line in llm.LEDGER.read_text().splitlines()]
    assert [r["status"] for r in rows] == ["reserved", "settled"]
    assert rows[0]["request_id"] == rows[1]["request_id"]
    assert llm.spent_usd() == pytest.approx(0.0001)


@pytest.mark.parametrize("provider,tier,expected", [
    ("Google AI Studio", "standard", ("Google AI Studio", "standard")),
    ({"private": "response"}, "unexpected\ntext", (None, None)),
])
def test_safe_transport_metadata(paid, monkeypatch, provider, tier, expected):
    def post(url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "usage": {"cost": 0.0001}, "provider": provider, "service_tier": tier,
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(llm.httpx, "post", post)
    result = invoke()
    assert (result.provider, result.service_tier) == expected
    assert 0 <= result.request_latency_ms <= result.latency_ms


def test_schema_is_strict_and_provider_must_support_it(paid):
    invoke(response_schema=SCHEMA, json_mode=True)
    assert paid[0]["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "contextvoice_response", "strict": True, "schema": SCHEMA}}
    assert paid[0]["provider"]["require_parameters"] is True


def test_schema_omits_temperature_when_catalog_does_not_support_it(paid, monkeypatch):
    monkeypatch.setattr(llm, "_model_metadata", lambda _: {"supported_parameters": ["response_format"]})
    invoke(response_schema=SCHEMA)
    assert "temperature" not in paid[0]


def test_legacy_json_mode_and_plain_text_still_work(paid):
    invoke(json_mode=True)
    invoke()
    assert paid[0]["response_format"] == {"type": "json_object"}
    assert "response_format" not in paid[1]


def test_wav_passed_unchanged_reserved_by_duration_and_never_logged(paid):
    part = wav_part(10)
    messages = [{"role": "user", "content": [{"type": "text", "text": "PRIVATE REQUEST"}, part]}]
    invoke(messages, response_schema=SCHEMA, budget_usd=.01)
    assert paid[0]["messages"] == messages
    assert paid[0]["provider"]["only"] == ["google-ai-studio"]
    assert paid[0]["provider"]["allow_fallbacks"] is False
    ledger = llm.LEDGER.read_text()
    reserved = json.loads(ledger.splitlines()[0])["cost_usd"]
    assert .001 < reserved < .01  # Base64-as-text would reserve > $.08 here.
    assert "PRIVATE REQUEST" not in ledger and part["input_audio"]["data"] not in ledger
    assert "private" not in ledger and "raw_input" not in ledger
    assert llm.spent_usd() == pytest.approx(.0001)


@pytest.mark.parametrize("mutate", [
    lambda p: p["input_audio"].update(data="not base64 SECRET"),
    lambda p: p["input_audio"].update(format="mp3"),
    lambda p: p["input_audio"].update(data=base64.b64encode(b"not a WAV").decode()),
    lambda p: p.update(type="image_url"),
    lambda p: p["input_audio"].update(url="https://private.invalid/audio"),
])
def test_bad_audio_refused_before_dispatch_or_reservation(paid, mutate):
    part = wav_part()
    mutate(part)
    with pytest.raises(ValueError) as error:
        invoke([{"role": "user", "content": [part]}])
    assert "SECRET" not in str(error.value)
    assert paid == [] and not llm.LEDGER.exists()


def test_truncated_wav_refused(paid):
    part = wav_part()
    raw = base64.b64decode(part["input_audio"]["data"])
    part["input_audio"]["data"] = base64.b64encode(raw[:-10]).decode()
    with pytest.raises(ValueError, match="truncated"):
        invoke([{"role": "user", "content": [part]}])
    assert paid == []


def test_unknown_audio_price_refused(paid, monkeypatch):
    monkeypatch.setattr(llm, "_pricing", lambda _: {"prompt": 1e-7, "completion": 5e-7, "request": 0})
    with pytest.raises(llm.BudgetExceeded, match="audio pricing"):
        invoke([{"role": "user", "content": [wav_part()]}])
    assert paid == []


def test_audio_timeout_retains_duration_reservation(paid, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda *a, **kw: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")))
    with pytest.raises(httpx.ReadTimeout):
        invoke([{"role": "user", "content": [wav_part(10)]}])
    assert llm.spent_usd() > .001


def test_schema_overhead_counts_toward_cap(paid):
    schema = {**SCHEMA, "description": "x" * 50_000}
    with pytest.raises(llm.BudgetExceeded):
        invoke(response_schema=schema, budget_usd=.005)
    assert paid == []


def test_unknown_cost_keeps_reservation(paid, monkeypatch):
    monkeypatch.setattr(llm.httpx, "post", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("POST", url), json={"choices": [{"message": {"content": "ok"}}]}))
    out = invoke()
    assert out.cost_usd == llm.spent_usd() > 0
    assert json.loads(llm.LEDGER.read_text().splitlines()[-1])["estimated"] is True


def test_catalog_tiers_use_worst_known_price(monkeypatch):
    monkeypatch.setattr(llm, "_model_metadata", lambda _: {"pricing": {
        "prompt": "1e-7", "completion": "5e-7", "audio": "2e-7",
        "overrides": [{"prompt": "5e-7", "completion": "2e-6", "audio": "8e-7"}]}})
    assert llm._pricing("test/model") == {"prompt": 5e-7, "completion": 2e-6, "request": 0, "audio": 8e-7}


def test_invalid_higher_tier_price_never_hidden_by_max(monkeypatch):
    monkeypatch.setattr(llm, "_model_metadata", lambda _: {"pricing": {
        "prompt": "1e-7", "completion": "5e-7", "overrides": [{"prompt": "NaN"}]}})
    with pytest.raises(llm.BudgetExceeded, match="Invalid model pricing"):
        llm._pricing("test/model")


def test_ollama_schema_format(paid):
    llm.chat([{"role": "user", "content": "JSON"}], "ollama/test", tag="local", response_schema=SCHEMA)
    assert paid[0]["format"] == SCHEMA
    assert not llm.LEDGER.exists()


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_partial_completion_rejected_but_charge_settled(paid, monkeypatch, reason):
    monkeypatch.setattr(llm.httpx, "post", lambda url, **kw: httpx.Response(
        200, request=httpx.Request("POST", url), json={"usage": {"cost": .002},
            "choices": [{"message": {"content": "partial"}, "finish_reason": reason}]}))
    with pytest.raises(RuntimeError, match="partial output"):
        invoke()
    assert llm.spent_usd() == pytest.approx(.002)
