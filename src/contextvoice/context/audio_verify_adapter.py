"""Explicit opt-in proposer/verifier adapter; shared pipeline owner wires it.

Use a DEV-frozen policy, never fit gates during dictation. This adapter owns short
GPU sessions and must run before any cloud call. It does not send network requests.
"""

from __future__ import annotations

from contextvoice.acoustic_verify.policy import verify
from contextvoice.acoustic_verify.stage import VerificationResult
from contextvoice.context.audio_candidates import (
    AudioProposalConfig,
    AudioTermRetriever,
    gate_proposals,
)


class AudioUnionVerifier:
    """Warm CPU retriever, exact supplied entities, unchanged acoustic selector.

    The measured primary uses BOTH sources and equal top-k=3; source-only ablations
    are evaluated by the replay runner before merging source-specific proposals.
    """

    def __init__(self, *, gate: dict, config: AudioProposalConfig | None = None, retriever=None):
        if set(gate) != {"sources", "max_spans", "top_k", "max_probability", "min_audio_cosine"}:
            raise ValueError("explicit frozen gate required")
        if gate["sources"] != ["phone", "audio"] or gate["top_k"] != 3:
            raise ValueError("adapter supports the measured two-source top-3 union")
        self.gate = dict(gate)
        self.retriever = retriever or AudioTermRetriever(config)

    def verify_local(self, audio, raw, ctx, local_engine, *, local_text=None):
        """Propose, release embedding GPU, then borrow one Whisper scoring session.

        Unsupported inputs/model failures preserve the prior local result. Pass
        this instance's method as an explicit app-owned callback; keep defaults off.
        """
        fallback = raw.text if local_text is None else local_text
        if not ctx or not ctx.terms or not raw.text.strip() or len(audio) > 30 * 16000:
            return VerificationResult(fallback, "skipped:unsupported_union_input")
        if getattr(local_engine, "effective_device", None) == "cpu":
            return VerificationResult(fallback, "unsupported:requires_cuda_float16")
        if getattr(local_engine, "model", "large-v3-turbo") not in {"large-v3-turbo", "turbo"}:
            return VerificationResult(fallback, "unsupported:requires_large_v3_turbo")
        try:
            proposed = self.retriever.propose(audio, raw, ctx)
            proposed = gate_proposals(proposed, **self.gate)
            with local_engine.session():
                backend = local_engine._ensure_backend()
                if getattr(getattr(backend, "model", None), "compute_type", None) != "float16":
                    return VerificationResult(fallback, "unsupported:requires_cuda_float16")
                result = verify(audio, raw, ctx, backend, proposed=proposed)
                text = result.apply(local_text)
        except Exception:  # noqa: BLE001 -- retain local output without payload-bearing error metadata.
            return VerificationResult(fallback, "fallback:union_error")
        return VerificationResult(
            text,
            "applied" if text != fallback else "unchanged",
            tuple(result.verified_spans),
            result.timings_ms,
            acoustic=result,
        )

    def close(self):
        self.retriever.close()
