"""Opt-in local-first audio escalation, with reference-free routing and merging.

Suggestion scores are lexical heuristics; Whisper word probabilities are engine
confidence, not calibrated probabilities of needing cloud. Context must already
be ranked from pre-recording information by the caller.
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from typing import Protocol

import numpy as np

from contextvoice.fusion.code_suggestions import suggest
from contextvoice.fusion.suggestions import _SYNTAX
from contextvoice.types import ContextBundle, Transcript

_WORD = re.compile(r"\S+")
_NEGATION = re.compile(r"\b(?:not|no|never|without|cannot|can't|don't|doesn't|didn't|won't)\b", re.I)


@dataclass(frozen=True)
class HybridConfig:
    candidate_score: float = 0.75
    low_word_prob: float = 0.35
    min_low_words: int = 1
    route_candidates: bool = True
    route_uncertain: bool = True
    confidence_content_only: bool = True
    merge_mode: str = "cloud"
    max_edit_words: int = 8

    def __post_init__(self):
        for name in ("candidate_score", "low_word_prob"):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be finite in [0, 1]")
        for name in ("min_low_words", "max_edit_words"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.merge_mode not in {"context", "cloud"}:
            raise ValueError("merge_mode must be context or cloud")


@dataclass(frozen=True)
class RouteDecision:
    escalate: bool
    reasons: tuple[str, ...] = ()
    candidates: tuple[str, ...] = ()
    low_words: int = 0
    confidence_words: int = 0
    max_candidate_score: float | None = None


def route(local: Transcript, ctx: ContextBundle | None, config: HybridConfig | None = None):
    """Inputs intentionally contain no reference, target, source or cohort labels."""
    cfg = config or HybridConfig()
    if not local.text.strip():
        return RouteDecision(False, ("empty_local",))
    scores = {}
    if cfg.route_candidates and ctx and ctx.terms:
        for span in suggest(local, ctx).spans:
            for candidate in span.candidates[1:]:
                scores[candidate.text] = max(scores.get(candidate.text, 0), candidate.score)
    candidates = tuple(sorted(t for t, score in scores.items() if score >= cfg.candidate_score))
    probabilities = [w.prob for w in local.words if math.isfinite(w.prob) and 0 <= w.prob <= 1
                     and (not cfg.confidence_content_only or
                          (len(w.text.strip(".,!?;:\"'()[]{}")) >= 3 and
                           w.text.strip(".,!?;:\"'()[]{}").casefold() not in _SYNTAX))]
    low = sum(p < cfg.low_word_prob for p in probabilities)
    reasons = []
    if candidates:
        reasons.append("context_candidate")
    if cfg.route_uncertain and low >= cfg.min_low_words:
        reasons.append("low_word_confidence")
    return RouteDecision(bool(reasons), tuple(reasons), candidates, low, len(probabilities),
                         max(scores.values()) if scores else None)


def _contains(text: str, term: str):
    return bool(term and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text))


def merge(local: Transcript, cloud: Transcript | None, ctx: ContextBundle | None,
          config: HybridConfig | None = None) -> Transcript:
    """Keep heard on failure/empty response. Context mode accepts bounded replacements.

    Never accept pure insertions, deletions or changed negation. An accepted cloud
    replacement must contain an exact ranked context term. Untouched local text,
    whitespace and punctuation remain exact; changed output has no word timings.
    """
    cfg = config or HybridConfig()
    if cloud is None or not cloud.text.strip():
        return local
    if cfg.merge_mode == "cloud":
        return replace(cloud, words=[], nbest=[], engine="hybrid")
    if not ctx or not ctx.terms:
        return local
    if _NEGATION.findall(local.text.casefold()) != _NEGATION.findall(cloud.text.casefold()):
        return local
    left, right = list(_WORD.finditer(local.text)), list(_WORD.finditer(cloud.text))
    # Preserve case so an exact context spelling can repair acronym casing.
    key = lambda m: m.group().strip(".,!?;:\"'()[]{}")
    matcher = SequenceMatcher(None, [key(m) for m in left], [key(m) for m in right], autojunk=False)
    edits = []
    def accept(i, j, a, b):
        heard = local.text[left[i].start():left[j - 1].end()]
        proposed = cloud.text[right[a].start():right[b - 1].end()]
        if _NEGATION.findall(heard.casefold()) != _NEGATION.findall(proposed.casefold()):
            return False
        # A whole replacement must be a context spelling, not prose around it.
        spelling = proposed.strip(".,!?;:\"'()[]{}")
        if any(spelling == term.text and not _contains(heard, term.text) for term in ctx.terms):
            edits.append((left[i].start(), left[j - 1].end(), proposed))
            return True
        return False
    for op, i, j, a, b in matcher.get_opcodes():
        if op != "replace" or max(j - i, b - a) > cfg.max_edit_words:
            continue
        if not accept(i, j, a, b) and j - i == b - a:
            for offset in range(j - i):
                accept(i + offset, i + offset + 1, a + offset, a + offset + 1)
    text = local.text
    for start, end, proposed in reversed(edits):
        text = text[:start] + proposed + text[end:]
    return local if text == local.text else Transcript(text=text, engine="hybrid")


class Engine(Protocol):
    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript: ...


@dataclass
class HybridResult:
    heard: Transcript
    transcript: Transcript
    route: RouteDecision
    cloud: Transcript | None = None
    cloud_status: str = "not_routed"
    timings_ms: dict[str, float] = field(default_factory=dict)


class HybridEngine:
    """Run local without hints, then explicit optional cloud with ranked context.

    Local exceptions propagate; every cloud failure falls back to heard. No retry.
    ``last_result`` preserves local evidence and safe status, never exception text.
    Caller owns GPU admission/model lifetime and precomputes ranked context.
    """
    name = "hybrid"
    is_cloud = True
    supports_context = True
    supports_nbest = False
    supports_word_timestamps = False
    needs_context_for_routing = True
    owns_gpu_lock = True

    def __init__(self, local_engine: Engine, cloud_engine: Engine | None = None, *,
                 allow_cloud: bool = False, config: HybridConfig | None = None):
        self.local_engine, self.cloud_engine = local_engine, cloud_engine
        self.allow_cloud, self.config = allow_cloud is True, config or HybridConfig()
        self.last_result: HybridResult | None = None

    def transcribe(self, audio, ctx=None):
        started = time.perf_counter()
        self.last_result = None
        stage = time.perf_counter()
        local = self.local_engine.transcribe(audio, None)
        times = {"local": (time.perf_counter() - stage) * 1000}
        stage = time.perf_counter()
        decision = route(local, ctx, self.config)
        times["route"] = (time.perf_counter() - stage) * 1000
        cloud, status = None, "not_routed"
        if decision.escalate:
            status = "disabled" if not self.allow_cloud else "unavailable"
            if self.allow_cloud and self.cloud_engine is not None:
                stage = time.perf_counter()
                try:
                    cloud = self.cloud_engine.transcribe(audio, ctx)
                    status = "ok" if cloud.text.strip() else "empty"
                except Exception:
                    status = "failed"
                times["cloud"] = (time.perf_counter() - stage) * 1000
        stage = time.perf_counter()
        output = merge(local, cloud, ctx, self.config)
        times["merge"] = (time.perf_counter() - stage) * 1000
        times["total"] = (time.perf_counter() - started) * 1000
        output = replace(output, latency_ms=times["total"])
        self.last_result = HybridResult(local, output, decision, cloud, status, times)
        return output


class WhisperHybridEngine(HybridEngine):
    """Lazy product factory; each local call releases its GPU lock before cloud.

    No retained CUDA session is exposed. Selecting this factory alone authorizes
    no upload: both construction and the runtime require explicit cloud consent.
    Defaults are the original ranked DEV-frozen policy, without acoustic veto.
    """
    supports_local_warmup = True

    def __init__(self, *, device="auto", allow_cloud=False, model=None,
                 config: HybridConfig | None = None, lock_timeout=5,
                 timeout=30, cpu_threads=2):
        from .whisper import WhisperEngine
        from .cloud import DEFAULT_GEMINI_MODEL, GeminiAudioEngine

        local = WhisperEngine(device=device, local_files_only=True,
                              lock_timeout=lock_timeout, cpu_threads=cpu_threads)
        cloud = GeminiAudioEngine(model or DEFAULT_GEMINI_MODEL, allow_cloud=True,
                                  max_context_terms=64, budget_usd=1.5,
                                  spend_tag="s2-hybrid", timeout=timeout, max_tokens=512) if allow_cloud is True else None
        super().__init__(local, cloud, allow_cloud=allow_cloud, config=config)
        self.is_cloud = allow_cloud is True
        self.model = model or DEFAULT_GEMINI_MODEL

    def warmup(self, audio):
        """Local probe only, releasing model on return; no residency claim."""
        return self.local_engine.transcribe(audio, None)

    def close(self):
        self.local_engine.close()
