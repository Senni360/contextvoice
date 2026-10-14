"""Public OpenRouter audio discovery; contains no credentials or paid transport.

The default models API omits dedicated STT models. Always query both catalogs.
Catalog presence, endpoint presence, successful requests and effective hints are
separate facts. In particular, a streaming model name does not prove streaming
audio uploads are supported by OpenRouter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Callable

import httpx

BASE = "https://openrouter.ai/api/v1"
STT_DOCS = "https://openrouter.ai/docs/guides/overview/multimodal/stt"
AUDIO_DOCS = "https://openrouter.ai/docs/guides/overview/multimodal/audio"
SCRIBE_DOCS = "https://openrouter.ai/blog/announcements/elevenlabs-on-openrouter/"


class CatalogError(RuntimeError):
    """Payload-free public metadata failure."""


@dataclass(frozen=True)
class HintPolicy:
    status: str  # documented, conditional, unsupported, unverified
    mechanism: str | None
    provider_tags: tuple[str, ...]
    reason: str
    source: str
    additional_mechanisms: tuple[str, ...] = ()


@dataclass(frozen=True)
class AudioModel:
    id: str
    name: str
    endpoint: str
    input_modalities: tuple[str, ...]
    output_modalities: tuple[str, ...]
    context_length: int | None
    pricing: dict
    pricing_basis: str  # per_audio_second, per_audio_hour, per_token, unknown
    pricing_source: str
    supported_parameters: tuple[str, ...]
    provider_endpoints: tuple[dict, ...]
    hints: HintPolicy
    language_support: dict
    streaming_audio_input: str = "not_documented_on_openrouter"
    request_text_limit_chars: int = 3000
    request_audio_limit_seconds: int = 60

    def to_dict(self) -> dict:
        result = asdict(self)
        result["architecture"] = {"input_modalities": list(self.input_modalities),
                                  "output_modalities": list(self.output_modalities)}
        return result


def select_hint_policy(model_id: str, provider_tags=(), *, endpoint=None) -> HintPolicy:
    """Only advertise hint field names documented for OpenRouter forwarding.

    `unverified` means no verified integration contract, not no provider feature.
    No private term values enter this metadata function.
    """
    tags = tuple(provider_tags)
    if endpoint == "chat/completions":
        return HintPolicy("documented", "messages.text", tags,
                          "Text context accompanies input_audio; no native keyword boost claim.", AUDIO_DOCS)
    if model_id.startswith("elevenlabs/scribe-"):
        return HintPolicy("unsupported", None, tags,
                          "OpenRouter STT allowlist excludes keyterms; unlisted fields are ignored.", SCRIBE_DOCS)
    if model_id == "deepgram/nova-3":
        return HintPolicy("unsupported", None, tags,
                          "Documented OpenRouter forwarding allowlist excludes keyterm/keywords.", STT_DOCS)
    if model_id == "microsoft/mai-transcribe-2" and "azure" in tags:
        return HintPolicy("documented", "provider.options.azure.phraseList.phrases", ("azure",),
                          "MAI2 OpenRouter model page documents phrase-list forwarding.",
                          "https://openrouter.ai/microsoft/mai-transcribe-2")
    if model_id == "assemblyai/universal-3-5-pro" and "assemblyai" in tags:
        return HintPolicy("documented", "provider.options.assemblyai.keyterms_prompt", ("assemblyai",),
                          "Official OpenRouter integration announcement documents up to100 keyterms and prior context.",
                          "https://www.assemblyai.com/blog/aai-on-openrouter",
                          ("provider.options.assemblyai.prompt", "provider.options.assemblyai.conversation_context"))
    if model_id.startswith("openai/whisper-large-v3") and "groq" in tags:
        return HintPolicy("conditional", "provider.options.groq.prompt", ("groq",),
                          "Only Groq receives this prompt; STT provider routing cannot be pinned.", STT_DOCS)
    return HintPolicy("unverified", None, tags,
                      "Provider may support hints; supported OpenRouter fields not verified. Top-level prompt ignored.", STT_DOCS)


def pricing_basis(model_id: str, endpoint: str) -> tuple[str, str]:
    """Keep raw prices and explicit units; never infer seconds from prompt alone."""
    source = "https://openrouter.ai/" + model_id
    if endpoint == "chat/completions":
        return "per_token", AUDIO_DOCS
    if model_id in {"microsoft/mai-transcribe-2", "microsoft/mai-transcribe-1.5"}:
        return "per_audio_hour", source
    if model_id in {"openai/gpt-4o-transcribe", "openai/gpt-4o-mini-transcribe", "google/gemini-3.5-transcribe"}:
        return "per_token", source
    # These model pages/catalog providers publish audio-second tariffs. Unknown
    # future STT models remain unknown until their billing unit is reviewed.
    seconds = {
        "elevenlabs/scribe-v2", "elevenlabs/scribe-v2-medical", "openai/gpt-transcribe",
        "openai/whisper-1", "openai/whisper-large-v3", "openai/whisper-large-v3-turbo",
        "google/chirp-3", "deepgram/nova-3", "assemblyai/universal-3-5-pro",
        "fish-audio/transcribe-1", "fish-audio/transcribe-1-pro", "meta/muse-voice-transcribe-1.0",
        "x-ai/grok-stt-1.0", "nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b",
        "nvidia/parakeet-tdt-0.6b-v3", "qwen/qwen3-asr-1.7b", "qwen/qwen3-asr-0.6b",
        "mistralai/voxtral-mini-transcribe", "mistralai/voxtral-mini-3b-2507",
        "mistralai/voxtral-small-24b-2507-stt",
    }
    return ("per_audio_second" if model_id in seconds else "unknown"), source


def language_support(model_id: str, endpoint: str) -> dict:
    """Document interface autodetection separately from per-language accuracy.

    Multilingual marketing language counts do not verify a particular language
    or code-switching. Only MAI2's OpenRouter page explicitly documents mixed
    speech here. Caller must retain spoken language and stratify English/Dutch.
    """
    stt = endpoint == "audio/transcriptions"
    mai2 = model_id == "microsoft/mai-transcribe-2"
    result = {
        "language_parameter": "optional ISO-639-1; omit for autodetection" if stt else "text instruction only",
        "autodetect": "documented_interface" if stt else "not_verified",
        "autodetect_source": STT_DOCS if stt else AUDIO_DOCS,
        "code_switching": "documented" if mai2 else "not_verified",
        "code_switching_source": "https://openrouter.ai/microsoft/mai-transcribe-2" if mai2 else None,
        "english_accuracy": "not_measured", "dutch_accuracy": "not_measured",
        "dutch_support": "not_verified", "mixed_accuracy": "not_measured",
        "evaluation_policy": "language=None; separate en/nl/mixed/unknown strata; no English-forced Dutch term misses",
    }
    if model_id == "assemblyai/universal-3-5-pro":
        result.update(
            autodetect="conflicting_documentation",
            autodetect_source="https://www.assemblyai.com/blog/aai-on-openrouter",
            provider_default="English per official AssemblyAI OpenRouter announcement; generic OpenRouter docs say autodetect",
            evaluation_policy="Explicit clip language for Dutch; exclude unsupported/mixed until language forwarding verified",
        )
    return result


def _rows(data):
    rows = data.get("data") if isinstance(data, dict) else data
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise CatalogError("Invalid models catalog shape")
    return rows


def build_catalog(default_data, transcription_data, endpoint_data=None) -> list[AudioModel]:
    """Pure metadata transform, deliberately drops descriptions/arbitrary fields."""
    merged = {}
    for row in [*_rows(default_data), *_rows(transcription_data)]:
        model_id = row.get("id")
        architecture = row.get("architecture") or {}
        inputs = architecture.get("input_modalities") or []
        outputs = architecture.get("output_modalities") or []
        if "audio" not in inputs and "transcription" not in outputs:
            continue
        if not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9_~./:-]+", model_id):
            raise CatalogError("Invalid public model identifier")
        merged[model_id] = row
    result = []
    for model_id, row in sorted(merged.items()):
        architecture = row.get("architecture") or {}
        outputs = tuple(architecture.get("output_modalities") or [])
        endpoint = "audio/transcriptions" if "transcription" in outputs else "chat/completions"
        endpoint_rows = (endpoint_data or {}).get(model_id, {}).get("endpoints", [])
        providers = tuple({k: ep.get(k) for k in ("tag", "provider_name", "pricing")}
                          for ep in endpoint_rows)
        tags = tuple(ep["tag"] for ep in providers if isinstance(ep.get("tag"), str))
        basis, source = pricing_basis(model_id, endpoint)
        result.append(AudioModel(
            id=model_id, name=row.get("name", model_id), endpoint=endpoint,
            input_modalities=tuple(architecture.get("input_modalities") or []), output_modalities=outputs,
            context_length=row.get("context_length"), pricing=row.get("pricing") or {},
            pricing_basis=basis, pricing_source=source,
            supported_parameters=tuple(row.get("supported_parameters") or []),
            provider_endpoints=providers, hints=select_hint_policy(model_id, tags, endpoint=endpoint),
            language_support=language_support(model_id, endpoint),
        ))
    return result


def _get(url: str, get: Callable) -> dict:
    try:
        response = get(url, timeout=30)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError
        return data
    except Exception as exc:
        # HTTP error bodies/URLs may echo request material. Never include str(exc).
        status = getattr(getattr(exc, "response", None), "status_code", None)
        suffix = f" (HTTP {status})" if isinstance(status, int) else ""
        raise CatalogError("Public OpenRouter metadata request failed" + suffix) from None


def fetch_catalog(*, get: Callable = httpx.get, include_endpoints=True) -> dict:
    """Unauthenticated public GETs only; failed endpoint metadata remains explicit."""
    default = _get(BASE + "/models", get)
    stt = _get(BASE + "/models?output_modalities=transcription", get)
    models = build_catalog(default, stt)
    endpoints, errors = {}, []
    if include_endpoints:
        for model in models:
            try:
                data = _get(BASE + "/models/" + model.id + "/endpoints", get).get("data")
                if not isinstance(data, dict):
                    raise CatalogError("Invalid endpoints shape")
                endpoints[model.id] = data
            except CatalogError:
                errors.append({"id": model.id, "status": "endpoint_metadata_unavailable"})
    models = build_catalog(default, stt, endpoints)
    return {
        "schema_version": 1, "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sources": [BASE + "/models", BASE + "/models?output_modalities=transcription"],
        "counts": {"default_models": len(_rows(default)), "transcription_models": len(_rows(stt)),
                   "audio_models": len(models)},
        "models": [model.to_dict() for model in models], "metadata_errors": errors,
        "reachability": "not_probed", "accuracy": "not_measured",
    }


def save_catalog(catalog: dict, path: Path) -> None:
    path = Path(path).resolve()
    if path.drive.upper() != "D:":
        raise ValueError("Catalog output must be on D:")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(catalog, ensure_ascii=True, indent=2), encoding="utf-8")
    temporary.replace(path)
