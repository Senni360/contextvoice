"""Opt-in timestamped OpenRouter batch chunks, never provider realtime audio.

StreamingSession owns overlap, stable prefixes and Stop. No GPU is used here.
Only llm.chat sends requests; private text/timings are never logged or persisted.
"""

from __future__ import annotations

import base64
import json
import math
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx
import numpy as np

from contextvoice import llm
from contextvoice.types import SAMPLE_RATE, ContextBundle, Transcript, WordHyp

from ._common import validated_audio
from .cloud import CloudASRError, CloudASRTimeout, _require_opt_in, _wav
from .openrouter_transcribe import HintPolicy, ranked_keyterms


@dataclass(repr=False)
class CloudChunkTranscript(Transcript):
    """Private transcript and words deliberately excluded from repr."""

    metadata: dict = field(default_factory=dict, repr=False)

    def __repr__(self):
        return f"CloudChunkTranscript(words={len(self.words)}, engine={self.engine!r})"


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _text_key(value):
    return re.sub(r"[\W_]", "", value.casefold())


def _words(metadata, text, seconds):
    raw = metadata.get("words")
    if raw is None or raw == []:
        return []
    if not isinstance(raw, list) or len(raw) > 8192:
        raise CloudASRError("Cloud chunk timestamps invalid")
    result = []
    previous_start = previous_end = 0.0
    for item in raw:
        if not isinstance(item, dict):
            raise CloudASRError("Cloud chunk timestamps invalid")
        token, start, end = item.get("word"), item.get("start"), item.get("end")
        confidence = item.get("confidence", 1.0)
        if (not isinstance(token, str) or not token.strip() or len(token) > 1024
                or not _number(start) or not _number(end)
                or not 0 <= start <= end <= seconds
                or start < previous_start or end < previous_end
                or not _number(confidence) or not 0 <= confidence <= 1):
            raise CloudASRError("Cloud chunk timestamps invalid")
        result.append(WordHyp(token.strip(), float(start), float(end), float(confidence)))
        previous_start, previous_end = start, end
    # A partial word list would silently discard unaligned text at Stop.
    if _text_key(" ".join(word.text for word in result)) != _text_key(text):
        raise CloudASRError("Cloud chunk timestamps do not cover returned text")
    return result


class CloudChunkEngine:
    """ASR protocol adapter for overlapping BATCH CLOUD CHUNKS.

    ``language=None`` requests autodetection. Explicit opt-in is required even
    before constructing a client. ``session()`` owns/warms a client for its
    duration; a supplied client is always caller-owned. Engine access is serial.
    Missing word timestamps stay provisional until Stop by default. After any
    prefix commit StreamingSession fails safely if timestamps disappear.
    HintPolicy must describe a supported OpenRouter provider.options field;
    Scribe hints remain unsupported and are omitted, including when requested.
    """

    is_cloud = True
    supports_nbest = False
    supports_word_timestamps = True  # Requested capability, validated per response.
    supports_streaming = False      # No streaming upload / WebSocket claim.
    mode = "overlapping_batch_cloud_chunks"

    def __init__(self, *, model="elevenlabs/scribe-v2", allow_cloud=False,
                 language=None, http_client=None, timeout_s=20,
                 max_audio_seconds=90, max_tokens=1024, hints=False,
                 hint_policy=None, max_keyterms=32,
                 missing_timestamps="provisional", tag="s3-cloud-stream", budget_usd=2.0):
        _require_opt_in(allow_cloud)
        if not isinstance(model, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.:-]+", model):
            raise ValueError("explicit OpenRouter model ID required")
        if language is not None and (not isinstance(language, str)
                                     or not re.fullmatch(r"[a-z]{2,3}", language)):
            raise ValueError("language must be ISO-639 or None")
        for name, value, maximum in (("timeout_s", timeout_s, 120),
                                     ("max_audio_seconds", max_audio_seconds, 90),
                                     ("budget_usd", budget_usd, 2)):
            if not _number(value) or not 0 < value <= maximum:
                raise ValueError(f"{name} outside supported bounds")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 2048:
            raise ValueError("max_tokens outside supported bounds")
        if type(max_keyterms) is not int or not 0 <= max_keyterms <= 64:
            raise ValueError("max_keyterms outside supported bounds")
        if type(hints) is not bool or (hint_policy is not None and not isinstance(hint_policy, HintPolicy)):
            raise ValueError("invalid hint policy")
        if missing_timestamps not in {"provisional", "error"}:
            raise ValueError("missing_timestamps must be provisional or error")
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", tag):
            raise ValueError("invalid spend tag")
        self.model, self.allow_cloud, self.language = model, allow_cloud, language
        self.timeout_s, self.max_audio_seconds, self.max_tokens = timeout_s, max_audio_seconds, max_tokens
        self.hints, self.hint_policy, self.max_keyterms = hints, hint_policy, max_keyterms
        self.missing_timestamps, self.tag, self.budget_usd = missing_timestamps, tag, budget_usd
        self.http_client = http_client
        self.name = "openrouter-chunks/" + model
        self.supports_context = hint_policy is not None and not model.startswith("elevenlabs/")
        self.last_metadata = {}
        self._lock = threading.RLock()
        self._session_client = None

    @contextmanager
    def session(self):
        """Reuse one client, close only owned clients, never acquire a GPU lock."""
        _require_opt_in(self.allow_cloud)
        with self._lock:
            if self.http_client is not None or self._session_client is not None:
                yield self
            else:
                with httpx.Client() as client:
                    self._session_client = client
                    try:
                        yield self
                    finally:
                        self._session_client = None

    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> CloudChunkTranscript:
        _require_opt_in(self.allow_cloud)
        with self._lock, self.session():
            return self._transcribe(audio, ctx)

    def _transcribe(self, audio, ctx):
        started = time.perf_counter()
        self.last_metadata = {}
        samples = validated_audio(audio)
        seconds = samples.size / SAMPLE_RATE
        if seconds > self.max_audio_seconds:
            raise ValueError("cloud chunk audio duration limit exceeded")
        if not samples.size:
            return CloudChunkTranscript("", engine=self.name,
                                        metadata={"request_sent": False, "status": "empty_audio"})
        options = {"response_format": "verbose_json", "timestamp_granularities": ["word"]}
        if self.language is not None:
            options["language"] = self.language
        policy = self.hint_policy if self.hints and self.supports_context else None
        terms = ranked_keyterms(ctx, min(self.max_keyterms, policy.max_terms), 1500) if policy else []
        if terms:
            fields = ({"phraseList": {"phrases": terms}} if policy.field == "phraseList.phrases"
                      else {policy.field: ", ".join(terms) if policy.field == "prompt" else terms})
            options["provider"] = {"options": {policy.provider_tag: fields}}
        # Conservative policy, not a measured tokenizer count. Audio is audio,
        # not base64-as-text; one byte per text token bounds spelling guidance.
        size_bound = math.ceil(seconds * 64) + len(json.dumps(options).encode()) + self.max_tokens + 512
        if size_bound > 8500:
            raise ValueError("cloud chunk exceeds conservative 8500 token-size policy")
        encoding_started = time.perf_counter()
        messages = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {
            "data": base64.b64encode(_wav(samples)).decode("ascii"), "format": "wav"}}]}]
        encoding_ms = (time.perf_counter() - encoding_started) * 1000
        try:
            result = llm.chat(messages, self.model, tag=self.tag, budget_usd=self.budget_usd,
                              endpoint="audio/transcriptions", transcription_options=options,
                              http_client=self.http_client if self.http_client is not None else self._session_client,
                              timeout=self.timeout_s, max_tokens=self.max_tokens, temperature=0.0)
        except llm.BudgetExceeded:
            raise llm.BudgetExceeded("Cloud chunk budget or pricing guard refused request") from None
        except httpx.TimeoutException:
            raise CloudASRTimeout("Cloud chunk timed out; request may still be billed") from None
        except Exception:  # noqa: BLE001 -- provider exceptions can echo private inputs.
            raise CloudASRError("Cloud chunk guarded transcription failed") from None
        text = getattr(result, "text", None)
        if not isinstance(text, str) or getattr(result, "finish_reason", None) in {"length", "error", "content_filter"}:
            raise CloudASRError("Cloud chunk incomplete response")
        metadata = getattr(result, "audio_metadata", {})
        if not isinstance(metadata, dict):
            raise CloudASRError("Cloud chunk timestamp metadata invalid")
        words = _words(metadata, text, seconds)
        if text.strip() and not words and self.missing_timestamps == "error":
            raise CloudASRError("Cloud chunk word timestamps unavailable")
        language = metadata.get("language")
        language = language if isinstance(language, str) and re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z]{2})?", language) else None
        cost = getattr(result, "cost_usd", None)
        request_ms = getattr(result, "request_latency_ms", None)
        self.last_metadata = {
            "mode": self.mode, "endpoint": "audio/transcriptions", "request_sent": True,
            "audio_seconds": seconds, "size_policy_bound": size_bound,
            "timestamps": "validated" if words else "missing_provisional",
            "word_count": len(words), "language": language, "language_hint": self.language,
            "hints_requested": self.hints, "hints_sent": bool(terms),
            "hint_kind": policy.field if policy else "unsupported", "keyterm_count": len(terms),
            "confidence_provided_words": sum("confidence" in w for w in (metadata.get("words") or [])),
            "cost_usd": cost if _number(cost) and cost >= 0 else None,
            "request_latency_ms": request_ms if _number(request_ms) and request_ms >= 0 else None,
            "encoding_ms": encoding_ms, "client_wall_ms": (time.perf_counter() - started) * 1000,
            "latency_kind": "batch_validation_encoding_guard_upload_http_return",
        }
        return CloudChunkTranscript(text.strip(), words, engine=self.name,
                                    latency_ms=self.last_metadata["client_wall_ms"],
                                    metadata=dict(self.last_metadata))
