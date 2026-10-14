"""BYOK chat client for OpenRouter (cloud) and Ollama (local), with a hard spend guard.

Every OpenRouter call is appended to RUNS_DIR/spend.jsonl. Calls are refused once the
ledger total reaches OPENROUTER_BUDGET_USD, so parallel workers cannot overspend.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import os
import re
import struct
import time
import uuid
import wave
from dataclasses import dataclass, field

import httpx
from filelock import FileLock

from .config import LOCKS_DIR, OPENROUTER_BUDGET_USD, RUNS_DIR, secret

LEDGER = RUNS_DIR / "spend.jsonl"
_LEDGER_LOCK = FileLock(str(LOCKS_DIR / "spend.lock"))

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_TRANSCRIPTIONS_URL = "https://openrouter.ai/api/v1/audio/transcriptions"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class ChatResult:
    text: str
    model: str
    cost_usd: float
    latency_ms: float
    usage: dict
    finish_reason: str | None = None
    request_latency_ms: float | None = None
    provider: str | None = None
    service_tier: str | None = None
    audio_metadata: dict = field(default_factory=dict, repr=False)


def spent_usd() -> float:
    """Recorded spend, including conservative reservations for unresolved calls."""
    with _LEDGER_LOCK:
        return _spent_unlocked()


def _spent_unlocked(tag: str | None = None) -> float:
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            cost = float(row.get("cost_usd", 0))
            if not math.isfinite(cost):
                raise ValueError("non-finite cost")
            if tag is None or row.get("tag") == tag:
                total += cost
        except (ValueError, json.JSONDecodeError):
            raise BudgetExceeded("Spend ledger is corrupt; refusing untracked paid calls") from None
    return max(0.0, total)


def _append(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"t": time.time(), **entry}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _model_metadata(model: str) -> dict:
    """Public catalog, cached for one hour; no keys or request content."""
    cache = RUNS_DIR / "openrouter-pricing.json"
    models = []
    if cache.exists() and time.time() - cache.stat().st_mtime < 3600:
        try:
            models = json.loads(cache.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    if not isinstance(models, list) or not models:
        response = httpx.get("https://openrouter.ai/api/v1/models", timeout=30)
        response.raise_for_status()
        models = response.json()["data"]
        # This contains public metadata only, never keys or prompt text.
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(models), encoding="utf-8")
    match = next((row for row in models if row.get("id") == model), None)
    if match is None or model.startswith(("openrouter/", "~")):
        raise BudgetExceeded(f"No fixed, known model pricing for {model}")
    return match


def _pricing(model: str) -> dict[str, float]:
    """Use worst catalog tier; refuse missing, invalid or dynamic prices."""
    pricing = _model_metadata(model).get("pricing")
    if not isinstance(pricing, dict) or not ("request" in pricing or {"prompt", "completion"} <= pricing.keys()):
        raise BudgetExceeded("Missing model pricing")
    try:
        tiers = [pricing, *pricing.get("overrides", [])]
        keys = ["prompt", "completion", "request"]
        if "audio" in pricing:
            keys.append("audio")
        prices = _tier_prices(tiers, pricing, keys)
    except (TypeError, ValueError, AttributeError):
        raise BudgetExceeded("Invalid model pricing") from None
    if any(not math.isfinite(value) or value < 0 for value in prices.values()):
        raise BudgetExceeded("Invalid model pricing")
    return prices


def _tier_prices(tiers: list[dict], pricing: dict, keys: list[str]) -> dict[str, float]:
    prices = {}
    for key in keys:
        values = [float(tier.get(key, pricing.get(key, 0))) for tier in tiers]
        if any(not math.isfinite(value) or value < 0 for value in values):
            raise BudgetExceeded("Invalid model pricing")
        prices[key] = max(values)
    return prices


def _validated_messages(messages: list[dict]) -> tuple[list[dict], float]:
    """Return a payload-free accounting copy and validated PCM WAV duration.

    Only text and inline input_audio WAV parts are supported. Header duration is
    checked against decoded PCM bytes; remote URLs and compressed formats have
    no trustworthy local duration and are refused. Errors never include payloads.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("chat requires nonempty messages")
    accounting, duration, decoded_bytes = [], 0.0, 0
    for message in messages:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise ValueError("messages must contain role and content only")
        if not isinstance(message["role"], str) or message["role"] not in {"system", "developer", "user", "assistant"}:
            raise ValueError("unsupported message role")
        content = message["content"]
        if isinstance(content, str):
            accounting.append(dict(message))
            continue
        if not isinstance(content, list) or not content:
            raise ValueError("content must be text or nonempty text/audio parts")
        parts = []
        for part in content:
            if not isinstance(part, dict):
                raise TypeError("invalid content part")
            if (part.get("type") == "text" and {"type", "text"} <= set(part)
                    and not set(part) - {"type", "text", "cache_control"}
                    and isinstance(part["text"], str)):
                control = part.get("cache_control")
                if control is not None and (
                    not isinstance(control, dict) or control.get("type") != "ephemeral"
                    or set(control) - {"type", "ttl"}
                    or control.get("ttl", "5m") not in {"5m", "1h"}
                ):
                    raise ValueError("unsupported text cache_control")
                parts.append(dict(part))
                continue
            audio = part.get("input_audio")
            if (part.get("type") != "input_audio" or set(part) != {"type", "input_audio"}
                    or not isinstance(audio, dict) or set(audio) != {"data", "format"}
                    or audio["format"] != "wav" or not isinstance(audio["data"], str)
                    or not audio["data"] or len(audio["data"]) > 28_000_000):
                raise ValueError("audio must be inline base64 PCM WAV (at most 20 MB)")
            try:
                raw = base64.b64decode(audio["data"], validate=True)
                decoded_bytes += len(raw)
                if decoded_bytes > 20_000_000:
                    raise ValueError
                if (raw[:4] != b"RIFF" or raw[8:12] != b"WAVE"
                        or len(raw) < 12 or struct.unpack_from("<I", raw, 4)[0] + 8 != len(raw)):
                    raise ValueError
                cursor, data_chunks = 12, 0
                while cursor < len(raw):
                    if cursor + 8 > len(raw):
                        raise ValueError
                    size = struct.unpack_from("<I", raw, cursor + 4)[0]
                    data_chunks += raw[cursor:cursor + 4] == b"data"
                    cursor += 8 + size + (size % 2)
                if cursor != len(raw) or data_chunks != 1:
                    raise ValueError
                with wave.open(io.BytesIO(raw), "rb") as wav:
                    channels, width, rate, frames = (wav.getnchannels(), wav.getsampwidth(),
                                                    wav.getframerate(), wav.getnframes())
                    if (channels not in (1, 2) or width not in (1, 2, 3, 4)
                            or not 8_000 <= rate <= 192_000 or frames <= 0
                            or wav.getcomptype() != "NONE"
                            or len(wav.readframes(frames + 1)) != frames * channels * width):
                        raise ValueError
                    seconds = frames / rate
            except (ValueError, binascii.Error, wave.Error, EOFError, OSError, struct.error):
                raise ValueError("invalid or truncated PCM WAV payload") from None
            if duration + seconds > 3600:
                raise ValueError("audio duration exceeds one hour")
            duration += seconds
            parts.append({"type": "input_audio", "input_audio": {"format": "wav"}})
        accounting.append({"role": message["role"], "content": parts})
    return accounting, duration


def _audio_endpoint_prices(model: str, structured: bool) -> tuple[dict, list[str]]:
    """Pin audio routing to endpoints whose separate audio tariff is known.

    OpenRouter max_price has no audio field. A text-price filter alone cannot
    bound audio charges, so fetch endpoint prices and disable provider fallback.
    """
    cache = RUNS_DIR / ("openrouter-audio-" + hashlib.sha256(model.encode()).hexdigest()[:16] + ".json")
    data = None
    if cache.exists() and time.time() - cache.stat().st_mtime < 3600:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    if not isinstance(data, dict):
        response = httpx.get(f"https://openrouter.ai/api/v1/models/{model}/endpoints", timeout=30)
        response.raise_for_status()
        data = response.json()["data"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data), encoding="utf-8")
    accepted = []
    for endpoint in data.get("endpoints", []):
        providers = ({"OpenAI"} if model in {"openai/gpt-audio", "openai/gpt-audio-mini"}
                     else {"Google", "Google AI Studio"})
        if endpoint.get("provider_name") not in providers:
            continue
        if structured and "response_format" not in endpoint.get("supported_parameters", []):
            continue
        tariff = endpoint.get("pricing", {})
        try:
            if "audio" not in tariff or not endpoint.get("tag"):
                continue
            tiers = [tariff, *tariff.get("overrides", [])]
            prices = _tier_prices(tiers, tariff, ["prompt", "completion", "request", "audio"])
            if any(not math.isfinite(v) or v < 0 for v in prices.values()):
                continue
        except (ValueError, TypeError, AttributeError, BudgetExceeded):
            continue
        accepted.append((endpoint["tag"], prices))
    if not accepted:
        raise BudgetExceeded("No known audio endpoint pricing")
    return ({k: max(p[k] for _, p in accepted) for k in accepted[0][1]},
            sorted({tag for tag, _ in accepted}))


def _selected_provider_prices(model: str, requested: list[str]) -> dict[str, float]:
    """Bound explicit fast-provider routing using its own tariff, not catalog minimum."""
    cache = RUNS_DIR / ("openrouter-provider-" + hashlib.sha256(model.encode()).hexdigest()[:16] + ".json")
    data = None
    if cache.exists() and time.time() - cache.stat().st_mtime < 3600:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    if not isinstance(data, dict):
        response = httpx.get(f"https://openrouter.ai/api/v1/models/{model}/endpoints", timeout=30)
        response.raise_for_status()
        data = response.json()["data"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(data), encoding="utf-8")
        temporary.replace(cache)
    chosen = {value.casefold() for value in requested}
    accepted = []
    for endpoint in data.get("endpoints", []):
        tag = str(endpoint.get("tag", "")).casefold()
        name = str(endpoint.get("provider_name", "")).casefold()
        if not (tag in chosen or name in chosen or tag.split("/")[0] in chosen):
            continue
        pricing = endpoint.get("pricing")
        if not isinstance(pricing, dict) or not {"prompt", "completion"} <= pricing.keys():
            raise BudgetExceeded("Requested provider has missing pricing")
        try:
            values = _tier_prices([pricing, *pricing.get("overrides", [])], pricing,
                                  ["prompt", "completion", "request"])
        except (TypeError, ValueError, AttributeError):
            raise BudgetExceeded("Requested provider has invalid pricing") from None
        if any(not math.isfinite(value) or value < 0 for value in values.values()):
            raise BudgetExceeded("Requested provider has invalid pricing")
        accepted.append(values)
    if not accepted:
        raise BudgetExceeded("Requested provider pricing is unavailable")
    return {key: max(prices[key] for prices in accepted) for key in accepted[0]}


def chat(
    messages: list[dict],
    model: str,
    *,
    tag: str,
    temperature: float | None = 0.0,
    max_tokens: int = 1024,
    json_mode: bool = False,
    response_schema: dict | None = None,
    schema_name: str = "contextvoice_response",
    reasoning: dict | None = None,
    timeout: float = 120,
    budget_usd: float | None = None,
    endpoint: str = "chat/completions",
    transcription_options: dict | None = None,
    http_client: httpx.Client | None = None,
    provider_preferences: dict | None = None,
) -> ChatResult:
    """model: "ollama/<name>" for local, anything else is an OpenRouter model id.

    tag: short label for the ledger, e.g. "synth-data" or "decoder-exp3".
    response_schema: raw JSON Schema, sent as strict json_schema (takes precedence
    over json_mode). Callers must still validate output locally. Inline input_audio
    supports validated PCM WAV on Gemini and explicitly priced OpenAI audio models.
    No input or response text
    is written to the spend ledger. reasoning is an optional OpenRouter preference.
    endpoint="audio/transcriptions" selects dedicated STT with one PCM WAV.
    transcription_options supplies language/format/provider-specific hints; text
    message parts are not implicitly forwarded to this endpoint.
    """
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    accounting, audio_seconds = _validated_messages(messages)
    if response_schema is not None:
        if not isinstance(response_schema, dict) or response_schema.get("type") != "object":
            raise ValueError("response_schema must be a JSON object schema")
        if not isinstance(schema_name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", schema_name):
            raise ValueError("invalid schema_name")
        json.dumps(response_schema, allow_nan=False)
    if reasoning is not None and (not isinstance(reasoning, dict)
                                 or set(reasoning) - {"effort", "max_tokens", "exclude", "enabled"}):
        raise ValueError("invalid reasoning preferences")
    if budget_usd is not None and (not math.isfinite(budget_usd) or budget_usd < 0):
        raise ValueError("budget_usd must be finite and nonnegative")
    if provider_preferences is not None:
        if (not isinstance(provider_preferences, dict) or set(provider_preferences) - {
            "order", "only", "sort", "allow_fallbacks"
        }):
            raise ValueError("unsupported provider preferences")
        for name in ("order", "only"):
            value = provider_preferences.get(name)
            if value is not None and (not isinstance(value, list) or not value
                                      or len(value) > 16
                                      or any(not isinstance(x, str) or not re.fullmatch(
                                          r"[A-Za-z0-9 ./_-]{1,128}", x) for x in value)):
                raise ValueError("invalid provider preference list")
        if provider_preferences.get("sort", "price") not in {"price", "throughput", "latency"}:
            raise ValueError("invalid provider sort")
        if "allow_fallbacks" in provider_preferences and type(provider_preferences["allow_fallbacks"]) is not bool:
            raise ValueError("invalid provider fallback preference")
    if endpoint not in {"chat/completions", "audio/transcriptions"}:
        raise ValueError("unsupported OpenRouter endpoint")
    if endpoint == "audio/transcriptions":
        if provider_preferences is not None:
            raise ValueError("transcription does not support provider routing preferences")
        if json_mode or response_schema is not None or reasoning is not None:
            raise ValueError("chat output controls are unsupported for transcription")
        return _transcription(messages, accounting, audio_seconds, model, tag=tag,
                              temperature=temperature, options=transcription_options,
                              timeout=timeout, budget_usd=budget_usd, http_client=http_client)
    if transcription_options is not None:
        raise ValueError("transcription_options requires the transcription endpoint")
    if model.startswith("ollama/"):
        if audio_seconds:
            raise ValueError("Ollama chat supports text only")
        return _ollama(messages, model.removeprefix("ollama/"), temperature, max_tokens,
                       json_mode, timeout, response_schema)

    key = secret("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY missing from .env")
    if not math.isfinite(OPENROUTER_BUDGET_USD) or OPENROUTER_BUDGET_USD < 0:
        raise BudgetExceeded("Global budget must be finite and nonnegative")
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if response_schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema_name, "strict": True, "schema": response_schema}}
    elif json_mode:
        body["response_format"] = {"type": "json_object"}
    if reasoning is not None:
        body["reasoning"] = reasoning
    if temperature is None:
        body.pop("temperature")
    # Reserve atomically before dispatch. Outstanding reservations count against
    # both caps; provider inference does not need to hold the ledger lock.
    t0 = time.perf_counter()
    selected_prices = (_selected_provider_prices(model, provider_preferences["only"])
                       if provider_preferences and provider_preferences.get("only") else {})
    with _LEDGER_LOCK:
        prices = _pricing(model)
        prices = {key: max(value, selected_prices.get(key, 0)) for key, value in prices.items()}
        if response_schema is not None:
            parameters = _model_metadata(model).get("supported_parameters")
            if isinstance(parameters, list) and "temperature" not in parameters:
                # require_parameters applies to routing. New reasoning models
                # may support schemas while rejecting any temperature value.
                body.pop("temperature", None)
        audio_bound = 0
        audio_providers = []
        if audio_seconds:
            metadata = _model_metadata(model)
            google_audio = model.startswith("google/gemini-")
            openai_audio = model in {"openai/gpt-audio", "openai/gpt-audio-mini"}
            if (not (google_audio or openai_audio) or "audio" not in prices
                    or "audio" not in metadata.get("architecture", {}).get("input_modalities", [])):
                raise BudgetExceeded("No supported, known audio pricing/token bound for model")
            endpoint_prices, audio_providers = _audio_endpoint_prices(model, "response_format" in body)
            prices = {k: max(v, endpoint_prices.get(k, 0)) for k, v in prices.items()}
            # Google documents 32 audio tokens/sec. OpenAI audio uses a larger
            # conservative bound. Per-part framing and outer multiplier add margin.
            audio_parts = sum(isinstance(m["content"], list) and
                              sum(p["type"] == "input_audio" for p in m["content"])
                              for m in accounting)
            audio_bound = math.ceil(audio_seconds * (128 if openai_audio else 64)) + 1024 * audio_parts
            if openai_audio:
                body["modalities"] = ["text"]  # No unbounded audio-output billing.
        # UTF-8 bytes give a conservative text-token bound, plus framing overhead.
        framing = {k: v for k, v in body.items() if k != "messages"}
        input_bound = len(json.dumps([accounting, framing, provider_preferences], ensure_ascii=False).encode("utf-8")) + 1024
        reserve = 2 * (input_bound * prices["prompt"] + audio_bound * prices.get("audio", 0)
                       + max_tokens * prices["completion"] + prices["request"])
        if _spent_unlocked() + reserve > OPENROUTER_BUDGET_USD:
            raise BudgetExceeded(f"OpenRouter budget ${OPENROUTER_BUDGET_USD} would be exceeded")
        if budget_usd is not None and _spent_unlocked(tag) + reserve > budget_usd:
            raise BudgetExceeded(f"Tag {tag} budget ${budget_usd} would be exceeded")
        body["provider"] = {"max_price": {
            "prompt": prices["prompt"] * 2_000_000,
            "completion": prices["completion"] * 2_000_000,
            "request": prices["request"] * 2,
        }}
        if provider_preferences:
            body["provider"].update(provider_preferences)
        if "response_format" in body:
            body["provider"]["require_parameters"] = True
        if audio_providers:
            requested = (provider_preferences or {}).get("only")
            if requested is not None:
                audio_providers = sorted(set(audio_providers) & set(requested))
                if not audio_providers:
                    raise BudgetExceeded("Requested audio provider lacks verified pricing")
            body["provider"].update(only=audio_providers, allow_fallbacks=False)
        request_id = uuid.uuid4().hex
        common = {"tag": tag, "model": model, "request_id": request_id}
        _append({**common, "status": "reserved", "cost_usd": reserve})
    request_started = time.perf_counter()
    try:
        r = (http_client.post if http_client is not None else httpx.post)(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {key}", "X-Title": "ContextVoice"},
            json=body,
            timeout=timeout,
        )
        request_ms = (time.perf_counter() - request_started) * 1000
        r.raise_for_status()
        data = r.json()
    except httpx.HTTPStatusError as exc:
        # Transport failures remain reserved because the server may have billed.
        if 400 <= exc.response.status_code < 500:
            with _LEDGER_LOCK:
                _append({**common, "status": "rejected", "cost_usd": -reserve})
        raise
    usage = data.get("usage") or {}
    reported = usage.get("cost")
    cost = reserve if reported is None else float(reported)
    if not math.isfinite(cost) or cost < 0:
        raise BudgetExceeded("Invalid provider cost; reservation retained")
    with _LEDGER_LOCK:
        _append({**common, "status": "settled", "cost_usd": cost - reserve,
                 "actual_cost_usd": cost, "estimated": reported is None,
                 "usage": {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens", "cost")
                           if k in usage and type(usage[k]) in (int, float) and math.isfinite(usage[k])}})
    ms = (time.perf_counter() - t0) * 1000
    choices = data.get("choices") or []
    if not choices or choices[0].get("finish_reason") == "error" or choices[0].get("error"):
        raise RuntimeError("LLM provider failed during generation; partial output discarded")
    finish_reason = choices[0].get("finish_reason")
    if finish_reason in {"length", "content_filter"}:
        raise RuntimeError("LLM provider did not complete output; partial output discarded")
    text = choices[0].get("message", {}).get("content") or ""
    if not isinstance(text, str):
        raise RuntimeError("LLM provider returned unsupported non-text content")  # noqa: TRY004 - legacy contract
    def safe_label(value):
        return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9 ./_-]{1,128}", value) else None

    return ChatResult(text=text, model=data.get("model", model), cost_usd=cost, latency_ms=ms,
                      usage=usage, finish_reason=finish_reason, request_latency_ms=request_ms,
                      provider=safe_label(data.get("provider")),
                      service_tier=safe_label(data.get("service_tier")))


# The STT catalog uses seconds for these duration models, but hours for MAI.
# Units are pinned from the official model pages; unknown units fail closed.
_STT_SECONDS = {
    "elevenlabs/scribe-v2", "elevenlabs/scribe-v2-medical",
    "fish-audio/transcribe-1", "fish-audio/transcribe-1-pro",
    "assemblyai/universal-3-5-pro", "meta/muse-voice-transcribe-1.0",
    "nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b",
    "mistralai/voxtral-small-24b-2507-stt", "mistralai/voxtral-mini-3b-2507",
    "mistralai/voxtral-mini-transcribe", "qwen/qwen3-asr-1.7b", "qwen/qwen3-asr-0.6b",
    "openai/gpt-transcribe", "x-ai/grok-stt-1.0", "deepgram/nova-3",
    "nvidia/parakeet-tdt-0.6b-v3", "google/chirp-3", "openai/whisper-large-v3",
    "openai/whisper-large-v3-turbo", "openai/whisper-1",
}
_STT_HOURS = {"microsoft/mai-transcribe-1.5", "microsoft/mai-transcribe-2"}
_STT_TOKENS = {"google/gemini-3.5-transcribe", "openai/gpt-4o-mini-transcribe",
               "openai/gpt-4o-transcribe"}


def _stt_metadata(model: str) -> dict:
    """Separate public catalog: the ordinary models list omits STT models."""
    cache = RUNS_DIR / "openrouter-transcription-pricing.json"
    rows = None
    if cache.exists() and time.time() - cache.stat().st_mtime < 3600:
        try:
            rows = json.loads(cache.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    if not isinstance(rows, list) or not rows:
        response = httpx.get("https://openrouter.ai/api/v1/models",
                             params={"output_modalities": "transcription"}, timeout=30)
        response.raise_for_status()
        rows = response.json()["data"]
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(rows), encoding="utf-8")
        temporary.replace(cache)
    match = next((row for row in rows if isinstance(row, dict) and row.get("id") == model), None)
    if not match or "transcription" not in match.get("architecture", {}).get("output_modalities", []):
        raise BudgetExceeded("Model is absent from the transcription catalog")
    return match


def _stt_reserve(model: str, seconds: float, option_bytes: int) -> float:
    metadata = _stt_metadata(model)
    pricing = metadata.get("pricing")
    if not isinstance(pricing, dict) or not {"prompt", "completion"} <= pricing.keys():
        raise BudgetExceeded("Missing transcription pricing")
    try:
        prices = _tier_prices([pricing, *pricing.get("overrides", [])], pricing,
                              ["prompt", "completion", "request"])
    except (TypeError, ValueError, AttributeError):
        raise BudgetExceeded("Invalid transcription pricing") from None
    if any(not math.isfinite(v) or v < 0 for v in prices.values()):
        raise BudgetExceeded("Invalid transcription pricing")
    if model in _STT_SECONDS | _STT_HOURS:
        if prices["completion"] != 0:
            raise BudgetExceeded("Duration transcription tariff changed; review required")
        units = max(1.0, seconds + 1.0) / (3600 if model in _STT_HOURS else 1)
        cost = units * prices["prompt"] + prices["request"]
    elif model in _STT_TOKENS:
        # A conservative bound for speech audio and text output; STT has no
        # max_tokens parameter. This is a reservation, never a billed-cost claim.
        bound = math.ceil(seconds * 256) + option_bytes + 2048
        cost = bound * (prices["prompt"] + prices["completion"]) + prices["request"]
    else:
        raise BudgetExceeded("Unknown transcription billing unit; review required")
    return max(0.000001, 2 * cost)


def _transcription(messages, accounting, seconds, model, *, tag, temperature, options,
                   timeout, budget_usd, http_client=None) -> ChatResult:
    """Guarded OpenRouter-only STT; inputs and provider errors never reach the ledger."""
    parts = [part["input_audio"] for message in messages
             if isinstance(message["content"], list) for part in message["content"]
             if part.get("type") == "input_audio"]
    if len(parts) != 1 or not 0 < seconds <= 120:
        raise ValueError("transcription requires exactly one PCM WAV, at most 120 seconds")
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - {
        "language", "response_format", "timestamp_granularities", "provider"
    }:
        raise ValueError("unsupported transcription options")
    if "language" in options and (not isinstance(options["language"], str)
                                    or not re.fullmatch(r"[a-z]{2,3}", options["language"])):
        raise ValueError("invalid transcription language")
    if options.get("response_format", "json") not in {"json", "verbose_json"}:
        raise ValueError("unsupported transcription response_format")
    granularities = options.get("timestamp_granularities")
    if granularities is not None and (not isinstance(granularities, list)
                                     or any(x not in {"word", "segment"} for x in granularities)):
        raise ValueError("invalid transcription timestamp_granularities")
    provider = options.get("provider")
    if provider is not None and (not isinstance(provider, dict) or set(provider) != {"options"}
                                 or not isinstance(provider["options"], dict)):
        raise ValueError("transcription provider supports only provider.options")
    try:
        option_bytes = len(json.dumps(options, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError):
        raise ValueError("invalid transcription options") from None
    if option_bytes > 16_000:
        raise ValueError("transcription context exceeds request limit")
    if temperature is not None and (not isinstance(temperature, (int, float))
                                    or not math.isfinite(temperature) or not 0 <= temperature <= 1):
        raise ValueError("invalid transcription temperature")
    key = secret("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY missing from .env")
    if not math.isfinite(OPENROUTER_BUDGET_USD) or OPENROUTER_BUDGET_USD < 0:
        raise BudgetExceeded("Global budget must be finite and nonnegative")
    # Public metadata fetch happens before acquiring the spend lock, so one slow
    # catalog request cannot serialize other workers' inference or settlement.
    t0 = time.perf_counter()
    reserve = _stt_reserve(model, seconds, option_bytes)
    common = {"tag": tag, "model": model, "request_id": uuid.uuid4().hex,
              "endpoint": "audio/transcriptions"}
    with _LEDGER_LOCK:
        if _spent_unlocked() + reserve > OPENROUTER_BUDGET_USD:
            raise BudgetExceeded(f"OpenRouter budget ${OPENROUTER_BUDGET_USD} would be exceeded")
        if budget_usd is not None and _spent_unlocked(tag) + reserve > budget_usd:
            raise BudgetExceeded(f"Tag {tag} budget ${budget_usd} would be exceeded")
        _append({**common, "status": "reserved", "cost_usd": reserve})
    body = {"model": model, "input_audio": parts[0], **options}
    if temperature is not None:
        body["temperature"] = temperature
    request_started = time.perf_counter()
    try:
        response = (http_client.post if http_client is not None else httpx.post)(OPENROUTER_TRANSCRIPTIONS_URL,
                              headers={"Authorization": f"Bearer {key}", "X-Title": "ContextVoice"},
                              json=body, timeout=timeout)
        request_ms = (time.perf_counter() - request_started) * 1000
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        if 400 <= code < 500:
            with _LEDGER_LOCK:
                _append({**common, "status": "rejected", "cost_usd": -reserve})
        raise RuntimeError(f"OpenRouter transcription rejected (HTTP {code})") from None
    except httpx.TimeoutException:
        raise RuntimeError("OpenRouter transcription timed out; reservation retained") from None
    except (httpx.RequestError, ValueError):
        raise RuntimeError("OpenRouter transcription failed; reservation retained") from None
    if not isinstance(data, dict):
        raise RuntimeError("Invalid transcription response; reservation retained")
    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        raise RuntimeError("Invalid transcription usage; reservation retained")
    reported = usage.get("cost")
    if reported is not None and (type(reported) not in (int, float)
                                  or not math.isfinite(reported) or reported < 0):
        raise BudgetExceeded("Invalid transcription cost; reservation retained")
    cost = reserve if reported is None else float(reported)
    with _LEDGER_LOCK:
        _append({**common, "status": "settled", "cost_usd": cost - reserve,
                 "actual_cost_usd": cost, "estimated": reported is None,
                 "usage": {k: v for k, v in usage.items()
                           if k in {"seconds", "input_tokens", "output_tokens", "total_tokens", "cost"}
                           and type(v) in (int, float) and math.isfinite(v)}})
    text = data.get("text")
    if not isinstance(text, str) or not text.strip() or data.get("error"):
        raise RuntimeError("OpenRouter transcription returned no complete text")
    metadata = {}
    language = data.get("language")
    if isinstance(language, str) and re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z]{2})?", language):
        metadata["language"] = language
    duration = data.get("duration")
    if type(duration) in (int, float) and math.isfinite(duration) and 0 <= duration <= 3600:
        metadata["duration"] = duration
    words = data.get("words")
    if isinstance(words, list) and len(words) <= 8192:
        cleaned = []
        for word in words:
            if not isinstance(word, dict):
                cleaned = []
                break
            token, start, end = word.get("word", word.get("text")), word.get("start"), word.get("end")
            if (not isinstance(token, str) or len(token) > 1024
                    or type(start) not in (int, float) or type(end) not in (int, float)
                    or not math.isfinite(start) or not math.isfinite(end)
                    or not 0 <= start <= end <= seconds + 1):
                cleaned = []
                break
            item = {"word": token, "start": start, "end": end}
            confidence = word.get("confidence")
            if type(confidence) in (int, float) and math.isfinite(confidence) and 0 <= confidence <= 1:
                item["confidence"] = confidence
            cleaned.append(item)
        if cleaned:
            metadata["words"] = cleaned
    return ChatResult(text=text, model=model, cost_usd=cost,
                      latency_ms=(time.perf_counter() - t0) * 1000,
                      request_latency_ms=request_ms, usage=usage, finish_reason="stop",
                      audio_metadata=metadata)


def _ollama(messages, model, temperature, max_tokens, json_mode, timeout, response_schema=None) -> ChatResult:
    body: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    if response_schema is not None:
        body["format"] = response_schema
    elif json_mode:
        body["format"] = "json"
    t0 = time.perf_counter()
    r = httpx.post(OLLAMA_URL, json=body, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    if data.get("done_reason") == "length":
        raise RuntimeError("Ollama did not complete output; partial output discarded")
    return ChatResult(
        text=data["message"]["content"],
        model=f"ollama/{model}",
        cost_usd=0.0,
        latency_ms=(time.perf_counter() - t0) * 1000,
        usage={k: data.get(k) for k in ("prompt_eval_count", "eval_count")},
        finish_reason=data.get("done_reason"),
    )
