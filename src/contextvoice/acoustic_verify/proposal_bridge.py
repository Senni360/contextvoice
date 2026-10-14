"""Bounded, opt-in teacher-forced evidence for exact generative proposals.

Scores are text compatibility with audio, including a language prior. They are
not probabilities of correctness. No reference labels, context, ASR or network
requests enter this bridge. Text-bearing state never appears in repr/summary.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from threading import RLock
from time import perf_counter

import numpy as np
from filelock import Timeout

from contextvoice.types import Transcript
from contextvoice.util import gpu_lock

from .scorer import ForcedWhisperScorer, pair_evidence

POLICY_ID = "s3-proposal-acoustic-engineering-v1"


def language_stratum(text: str, hint: str | None = None) -> str:
    """Conservative text heuristic when no corpus language hint is supplied.

    Neither text heuristics nor app transcripts establish spoken-language gold.
    Non-English/unknown strata abstain in this English-only forced scorer.
    """
    if hint is not None:
        return {
            "en": "en",
            "english": "en",
            "en-us": "en",
            "en-gb": "en",
            "nl": "nl",
            "dutch": "nl",
            "nl-nl": "nl",
            "mixed": "mixed",
        }.get(hint.casefold(), "undetermined")
    words = re.findall(r"[a-z]+", text.casefold())
    nl_words = (
        "de het een ik jij je hij zij wij jullie niet wel maar ook nog naar van voor "
        "dat dit deze die zijn hebben heeft heb wordt worden als om met mijn jouw "
        "onze graag kunnen kun kan moet doen dus even alleen helemaal eigenlijk "
        "gewoon iets niets wat hoe waar wanneer waarom welke bijvoorbeeld volgende "
        "zouden zullen omdat dan laten zelf meer minder alles altijd nooit hier daar "
        "nu geen goed nieuwe veel tegen over door weer uit aan bij tot zo ze vind "
        "weten weet misschien al eens onzin bedankt alsjeblieft"
    )
    en_words = (
        "the a an i you he she they their your my our and or but not please would "
        "should could can will do does this these those that with from for what "
        "how why when which want need make change update use then now just about "
        "also only have has had been some all every more most very"
    )
    nl, en = set(nl_words.split()), set(en_words.split())
    dutch, english = sum(w in nl for w in words), sum(w in en for w in words)
    if dutch >= 2 and english >= 2 and min(dutch, english) / max(dutch, english) >= 0.35:
        return "mixed"
    if dutch >= 2 and dutch > english:
        return "nl"
    if english >= 1 and dutch == 0 or english >= 2 and english > dutch:
        return "en"
    return "undetermined"


@dataclass(frozen=True)
class ProposalAcousticConfig:
    """Engineering defaults frozen before replay, not fitted accuracy thresholds."""

    min_mean_delta: float = 0.0
    min_local_delta: float = 0.0
    max_proposals: int = 16
    max_text_chars: int = 4000
    following_tokens: int = 3
    batch_size: int = 4
    lock_timeout: float = 0.0

    def __post_init__(self):
        for value in (self.min_mean_delta, self.min_local_delta, self.lock_timeout):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("thresholds and timeout must be finite numbers")
        if self.lock_timeout < 0:
            raise ValueError("timeout must be nonnegative")
        for value, low, high in (
            (self.max_proposals, 1, 64),
            (self.max_text_chars, 1, 12000),
            (self.following_tokens, 0, 16),
            (self.batch_size, 1, 8),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError("invalid bounded scoring configuration")


def _field(span, name):
    return span.get(name) if isinstance(span, Mapping) else getattr(span, name, None)


def _abstain(status):
    return {
        "accepted": None,
        "measured": False,
        "audio_mean_delta": None,
        "status": status,
        "policy_id": POLICY_ID,
    }


class ProposalAcousticScorer:
    """One-utterance callback; prepare disjoint spans to batch one GPU session.

    Construction is lazy. The engine is borrowed, never closed by this adapter.
    Its session controls backend lifetime; no backend or encoded audio is cached
    here. Use once per utterance, outside network calls. A busy GPU abstains.
    """

    def __init__(self, audio, raw: Transcript | str, local_engine, *, config=None, language=None):
        self.config = config or ProposalAcousticConfig()
        self._raw = raw.text if isinstance(raw, Transcript) else raw
        if not isinstance(self._raw, str):
            raise TypeError("raw must be a string or Transcript")
        self.language = language_stratum(self._raw, language)
        self._engine = local_engine
        self._audio = np.asarray(audio).copy()
        self._cache = {}
        self._mutex = RLock()
        self._batches = 0
        self._latency_ms = 0.0
        self._scoring_ms = 0.0
        self._session_setup_ms = 0.0
        self._session_release_ms = 0.0
        self._initial_status = None
        if (
            self._audio.ndim != 1
            or self._audio.dtype.kind != "f"
            or not self._audio.size
            or not np.isfinite(self._audio).all()
        ):
            self._initial_status = "unsupported:invalid_audio"
        elif self._audio.size > 30 * 16000:
            self._initial_status = "unsupported:audio_over_30s"
        elif not self._raw.strip() or len(self._raw) > self.config.max_text_chars:
            self._initial_status = "unsupported:forced_text"
        elif self.language != "en":
            self._initial_status = "unsupported:language_" + self.language

    def __repr__(self):
        return f"ProposalAcousticScorer({self.summary()!r})"

    def _key(self, span):
        start, end = _field(span, "start"), _field(span, "end")
        heard, proposed = _field(span, "heard"), _field(span, "proposed")
        if (
            type(start) is not int
            or type(end) is not int
            or not isinstance(heard, str)
            or not isinstance(proposed, str)
            or not 0 <= start <= end <= len(self._raw)
            or self._raw[start:end] != heard
        ):
            return None
        return start, end, heard, proposed

    def __call__(self, span) -> dict:
        with self._mutex:
            key = self._key(span)
            if key is None:
                return _abstain("unsupported:stale_span")
            if key not in self._cache:
                self.prepare([span])
            return dict(self._cache.get(key, _abstain("unsupported:proposal_limit")))

    def prepare(self, spans: Iterable) -> ProposalAcousticScorer:
        """Score bounded exact rewrites together; duplicates reuse evidence.

        Insertions/deletions abstain: token likelihood does not establish that
        unsupported extra/missing content was spoken. Longer audio is not cropped
        using guessed alignment. The caller's raw text never gets modified.
        """
        with self._mutex:
            pending = []
            remaining = self.config.max_proposals - len(self._cache)
            for span in islice(spans, self.config.max_proposals):
                if remaining <= 0:
                    break
                key = self._key(span)
                if key is None or key in self._cache or key in pending:
                    continue
                remaining -= 1
                status = self._initial_status
                if not key[2].strip() or not key[3].strip():
                    status = "unsupported:insertion_or_deletion"
                elif key[2] == key[3]:
                    status = "skipped:unchanged"
                elif key[2].casefold() == key[3].casefold():
                    status = "skipped:case_only"
                elif len(self._raw) - len(key[2]) + len(key[3]) > self.config.max_text_chars:
                    status = "unsupported:forced_text"
                if status:
                    self._cache[key] = _abstain(status)
                else:
                    pending.append(key)
            if pending:
                self._score(pending)
        return self

    def _score(self, pending):
        started = perf_counter()
        texts = [
            self._raw,
            *[self._raw[:a] + candidate + self._raw[b:] for a, b, _heard, candidate in pending],
        ]
        self._batches += 1
        try:
            if (
                self._engine.effective_device != "cuda"
                or self._engine.model not in {"large-v3-turbo", "turbo"}
                or getattr(self._engine, "language", "en") not in {"en", None}
            ):
                status = "unsupported:requires_english_cuda_turbo"
                scored = None
            else:
                # Preserve LazyEngine's mutex -> GPU lock order. Its GPU guard
                # reenters this same process-wide lock inside session().
                with self._engine._mutex, gpu_lock(timeout=self.config.lock_timeout):
                    session_tick = perf_counter()
                    with self._engine.session():
                        self._session_setup_ms += (perf_counter() - session_tick) * 1000
                        scored, status = self._borrow_score(texts)
                        release_tick = perf_counter()
                    self._session_release_ms += (perf_counter() - release_tick) * 1000
            if scored is None:
                for key in pending:
                    self._cache[key] = _abstain(status)
                return
            self._scoring_ms += scored["latency_ms"]
            index = {row["text"]: row for row in scored["scores"]}
            for key, rewrite in zip(pending, texts[1:]):
                evidence = pair_evidence(
                    index[self._raw], index[rewrite], following_tokens=self.config.following_tokens
                )
                mean, local = evidence["audio_mean_delta"], evidence["audio_local_delta"]
                if not math.isfinite(mean) or not math.isfinite(local):
                    raise ValueError("invalid evidence")
                if index[self._raw]["tokens"] == index[rewrite]["tokens"]:
                    self._cache[key] = _abstain("unsupported:identical_tokens")
                    continue
                accepted = (
                    mean >= self.config.min_mean_delta and local >= self.config.min_local_delta
                )
                self._cache[key] = {
                    "accepted": bool(accepted),
                    "measured": True,
                    "audio_mean_delta": mean,
                    "audio_local_delta": local,
                    "status": "supported" if accepted else "vetoed",
                    "policy_id": POLICY_ID,
                }
        except Timeout:
            for key in pending:
                self._cache[key] = _abstain("unavailable:gpu_busy")
        except Exception:  # noqa: BLE001 -- native errors can contain private forced text.
            # Provider/native exceptions may contain private forced text. Do not
            # retain exception strings, traceback objects or borrowed backends.
            for key in pending:
                self._cache[key] = _abstain("fallback:acoustic_error")
        finally:
            self._latency_ms += (perf_counter() - started) * 1000

    def _borrow_score(self, texts):
        # This frame unwinds before session releases the native backend/lock.
        backend = self._engine._ensure_backend()
        if getattr(getattr(backend, "model", None), "compute_type", None) != "float16":
            return None, "unsupported:requires_float16"
        return ForcedWhisperScorer(backend, batch_size=self.config.batch_size).score(
            self._audio, texts, include_silence=False
        ), None

    def summary(self) -> dict:
        """Aggregate-only diagnostic metadata; total includes model/lock/session."""
        with self._mutex:
            return {
                "policy_id": POLICY_ID,
                "language": self.language,
                "proposals": len(self._cache),
                "measured": sum(v["measured"] for v in self._cache.values()),
                "supported": sum(v["accepted"] is True for v in self._cache.values()),
                "vetoed": sum(v["accepted"] is False for v in self._cache.values()),
                "statuses": dict(Counter(v["status"] for v in self._cache.values())),
                "batches": self._batches,
                "total_ms": self._latency_ms,
                "scoring_ms": self._scoring_ms,
                "session_setup_ms": self._session_setup_ms,
                "session_release_ms": self._session_release_ms,
            }


def make_proposal_callback(audio, raw, local_engine, *, spans=None, config=None, language=None):
    """Construct a gate-compatible callable, optionally preparing one batch."""
    callback = ProposalAcousticScorer(audio, raw, local_engine, config=config, language=language)
    if spans is not None:
        callback.prepare(spans)
    return callback
