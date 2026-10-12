"""Small app-facing callables returning the shared pipeline contracts."""

from __future__ import annotations

from contextvoice.types import ContextBundle, PhoneSeq, RichTranscript, Transcript

from .rescore import NBestRescorer
from .spans import ConstrainedSpanDecoder


def rescore(
    transcript: Transcript,
    ctx: ContextBundle | None = None,
    *,
    model: str = "ollama/qwen2.5:3b",
    **options,
) -> Transcript:
    """Return an existing full-utterance hypothesis, retaining ASR on failure.

    For scores/status/latency use NBestRescorer(...).rescore(...) directly.
    """
    return NBestRescorer(model=model, **options).rescore(transcript, ctx).transcript


def decode(
    transcript: Transcript | RichTranscript,
    phones: PhoneSeq | None = None,
    ctx: ContextBundle | None = None,
    *,
    model: str = "ollama/qwen2.5:3b",
    **options,
) -> RichTranscript:
    """Return a rich transcript after candidate-only, phoneme-gated LLM choice.

    Raw Transcript input uses its ASR word timing/confidence for candidate spans.
    RichTranscript input (including fusion's subtype) preserves its spans and
    rendering method; an explicit phones argument replaces its phone evidence.
    For decisions/status/latency use ConstrainedSpanDecoder directly.
    """
    engine = ConstrainedSpanDecoder(model=model, **options)
    if isinstance(transcript, RichTranscript):
        if phones is not None:
            from dataclasses import replace

            transcript = replace(transcript, phones=phones)
        return engine.decode(transcript, ctx).rich
    if not isinstance(transcript, Transcript):
        raise TypeError("decode expects Transcript or RichTranscript")
    return engine.transcribe(transcript, phones, ctx).rich
