"""Opt-in production-facing entry point, borrowing the caller's Whisper session."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

from contextvoice.types import ContextBundle, Transcript

from .policy import POLICY_ID, AcousticResult, VerifiedSpan, verify


@dataclass
class VerificationResult:
    text: str
    status: str
    verified_spans: tuple[VerifiedSpan, ...] = ()
    timings_ms: dict[str, float] = field(default_factory=dict)
    policy_id: str = POLICY_ID
    confidence: None = None
    acoustic: AcousticResult | None = field(default=None, repr=False)


def verify_local(
    audio,
    raw: Transcript,
    ctx: ContextBundle | None,
    local_engine,
    *,
    local_text: str | None = None,
) -> VerificationResult:
    """Frozen raw-only recovery or augmentation preserving supplied local choices.

    The caller MUST hold local_engine.session() and release it before network.
    Never keep this model borrower or backend past that session. Unsupported
    windows/devices/models and model errors retain the exact previous local text.
    Call after raw ASR; this stage performs neither ASR nor LLM resolution.
    """
    fallback = raw.text if local_text is None else local_text
    started = perf_counter()

    def retained(status):
        return VerificationResult(
            fallback, status, timings_ms={"total": (perf_counter() - started) * 1000}
        )

    if not raw.text.strip():
        return retained("skipped:empty")
    if len(audio) > 30 * 16000:
        return retained("unsupported:audio_over_30s")
    if getattr(local_engine, "effective_device", None) == "cpu":
        return retained("unsupported:requires_cuda_float16")
    model = getattr(local_engine, "model", None)
    if model is not None and model not in {"large-v3-turbo", "turbo"}:
        return retained("unsupported:requires_large_v3_turbo")
    try:
        backend = local_engine._ensure_backend()
        compute_type = getattr(getattr(backend, "model", None), "compute_type", None)
        if compute_type is not None and compute_type != "float16":
            return retained("unsupported:requires_cuda_float16")
        result = verify(audio, raw, ctx or ContextBundle(), backend)
        text = result.apply(local_text)
    except ValueError:
        return retained("fallback:unsupported_local_edit_or_input")
    except Exception:  # noqa: BLE001 -- public metadata must not echo private model errors.
        return retained("fallback:acoustic_error")
    return VerificationResult(
        text=text,
        status="applied" if text != fallback else "unchanged",
        verified_spans=tuple(result.verified_spans),
        timings_ms={**result.timings_ms, "total": (perf_counter() - started) * 1000},
        acoustic=result,
    )
