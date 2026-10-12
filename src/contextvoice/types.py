"""Shared data contracts. Owned by the orchestrator: workers import these, they do not edit them.

If you need an extra field, subclass or wrap in your own module and say so in your summary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

SAMPLE_RATE = 16_000  # every engine receives mono float32 audio at 16 kHz


# ---------------------------------------------------------------- context


TermKind = Literal["identifier", "file", "proper_noun", "jargon", "phrase", "other"]


@dataclass
class Term:
    """Something the user might say that generic ASR is likely to get wrong."""

    text: str  # written form exactly as it should appear, e.g. "useState", "AuthProvider.tsx"
    spoken_forms: list[str] = field(default_factory=list)  # e.g. ["use state"], ["auth provider"]
    weight: float = 1.0  # relevance in [0, 1+]; higher = more likely to be meant
    kind: TermKind = "other"
    source: str = ""  # where it came from: "repo:src/api.ts", "chat", "markdown:PLAN.md"
    ipa: str | None = None  # cached phonemisation of the main spoken form


@dataclass
class ContextBundle:
    """Everything known about what the user is working on, at the moment they speak."""

    terms: list[Term] = field(default_factory=list)
    snippets: list[str] = field(default_factory=list)  # short raw text: last chat turns, plan excerpt
    summary: str = ""  # one-paragraph description usable as an ASR prompt

    def top_terms(self, n: int) -> list[Term]:
        return sorted(self.terms, key=lambda t: t.weight, reverse=True)[:n]


# ---------------------------------------------------------------- ASR


@dataclass
class WordHyp:
    text: str
    start: float  # seconds
    end: float
    prob: float  # engine confidence in [0, 1]; 1.0 if the engine gives none
    alternatives: list[tuple[str, float]] = field(default_factory=list)  # other candidates, scored


@dataclass
class Transcript:
    text: str
    words: list[WordHyp] = field(default_factory=list)
    engine: str = ""
    nbest: list[tuple[str, float]] = field(default_factory=list)  # full-utterance alternatives
    latency_ms: float = 0.0


# ---------------------------------------------------------------- phonetics


@dataclass
class Phone:
    symbol: str  # IPA symbol as emitted by the phoneme model
    start: float
    end: float
    prob: float = 1.0


@dataclass
class PhoneSeq:
    phones: list[Phone] = field(default_factory=list)
    engine: str = ""
    latency_ms: float = 0.0

    @property
    def ipa(self) -> str:
        return " ".join(p.symbol for p in self.phones)

    def slice(self, start: float, end: float) -> list[Phone]:
        return [p for p in self.phones if p.end > start and p.start < end]


# ---------------------------------------------------------------- fused output


SpanSource = Literal["asr", "phonetic", "context", "llm"]


@dataclass
class Candidate:
    text: str
    score: float  # calibrated-ish probability in [0, 1]
    source: SpanSource = "asr"
    term: Term | None = None


@dataclass
class Span:
    """A stretch of the utterance. Certain spans have exactly one candidate."""

    heard: str  # what the base ASR wrote
    start: float
    end: float
    candidates: list[Candidate] = field(default_factory=list)  # best first

    @property
    def best(self) -> str:
        return self.candidates[0].text if self.candidates else self.heard

    @property
    def ambiguous(self) -> bool:
        return len(self.candidates) > 1


@dataclass
class RichTranscript:
    spans: list[Span] = field(default_factory=list)
    base: Transcript | None = None
    phones: PhoneSeq | None = None

    def plain(self) -> str:
        """Best guess as normal text."""
        return " ".join(s.best for s in self.spans).strip()

    def annotated(self, min_alt_score: float = 0.15) -> str:
        """The LLM-facing format (see docs/RICH_FORMAT.md):

        certain spans are plain text; uncertain ones become
        [[heard "off provider" | AuthProvider 0.91 | auth provider 0.40]]
        """
        out: list[str] = []
        for s in self.spans:
            alts = [c for c in s.candidates if c.score >= min_alt_score]
            if len(alts) <= 1:
                out.append(s.best)
                continue
            opts = " | ".join(f"{c.text} {c.score:.2f}" for c in alts)
            out.append(f'[[heard "{s.heard}" | {opts}]]')
        return " ".join(out).strip()


# ---------------------------------------------------------------- audio helper


def as_mono16k(audio: np.ndarray, sr: int, *, channel_axis: int | None = None) -> np.ndarray:
    """Convert PCM/float audio to mono float32 at 16 kHz.

    For short channel-first arrays, pass channel_axis=0 explicitly; layout cannot
    be inferred unambiguously when both dimensions are small. Default is frames
    by channels, with automatic detection of common long channel-first arrays.
    """
    if sr <= 0:
        raise ValueError("sample rate must be positive")
    a = np.asarray(audio)
    if a.ndim not in (1, 2):
        raise ValueError("audio must be mono or a two-dimensional channel array")
    if a.dtype.kind == "i":
        # Scale before channel averaging, which otherwise loses the PCM dtype.
        a = a.astype(np.float32) / float(2 ** (a.dtype.itemsize * 8 - 1))
    elif a.dtype.kind == "u":
        midpoint = float(2 ** (a.dtype.itemsize * 8 - 1))
        a = (a.astype(np.float32) - midpoint) / midpoint
    elif a.dtype.kind != "f":
        raise ValueError("audio must contain real numeric samples")
    if a.ndim == 2:
        # SoundFile uses (samples, channels). Also accept common channel-first arrays.
        if channel_axis is None:
            channel_axis = 0 if a.shape[0] <= 8 and a.shape[1] > 8 else 1
        if channel_axis not in (0, 1):
            raise ValueError("channel_axis must be 0 or 1")
        if a.shape[channel_axis] == 0:
            raise ValueError("audio has no channels")
        a = a.mean(axis=channel_axis)
    a = a.astype(np.float32)
    if not np.isfinite(a).all():
        raise ValueError("audio contains non-finite samples")
    if sr != SAMPLE_RATE and a.size:
        import librosa

        a = librosa.resample(a, orig_sr=sr, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(a, dtype=np.float32)
