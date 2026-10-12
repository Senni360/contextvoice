"""Conservative controls experiment; matching restrictions for both phone routes.

This is an opt-in research policy, not a new production decoder default. Phones
can support spelling restoration; they cannot establish semantic identifier intent.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from contextvoice.fusion import fuse
from contextvoice.fusion.config import FusionConfig
from contextvoice.fusion.matcher import _normal
from contextvoice.fusion.policy import format_restoration
from contextvoice.types import Candidate

from ._chat import strict_json
from .controls_cache import canonical_digest
from .experiment import heard_first, no_phone_choice
from .spans import ConstrainedSpanDecoder

TAG = "decoder-controls"
BUDGET_USD = 2


def conservative_config(**overrides) -> FusionConfig:
    """Fail closed unless the merged guard API is available."""
    config = FusionConfig(mode="conservative", **overrides)
    if config.mode != "conservative" or not config.exact_mappings:
        raise ValueError("controls require conservative fusion with exact mappings")
    return config


def orthographic_candidate(candidate: Candidate, config: FusionConfig) -> bool:
    """Identical semantic allowlist for LLM choices with and without phones."""
    if candidate.term is None or candidate.text != candidate.term.text:
        return False
    ambiguous = {_normal(s) for s in config.ambiguous_spoken_forms}
    letters = lambda text: "".join(c for c in text.casefold() if c.isalnum())
    # An alternate stored spelling or absent spoken_forms cannot turn the
    # already-declared use state/click house ambiguity into identifier intent.
    if letters(candidate.text) in {letters(s) for s in config.ambiguous_spoken_forms}:
        return False
    return any(
        _normal(form) not in ambiguous and format_restoration(form, candidate.text)
        for form in (candidate.term.spoken_forms or [candidate.term.text])
    )


def guarded_candidates(rich, config: FusionConfig):
    """Filter suggestions before any model sees them; preserve lossless subtype."""
    safe = heard_first(rich)
    spans, audit = [], []
    for index, span in enumerate(safe.spans):
        allowed = [replace(span.candidates[0])]
        for candidate in span.candidates[1:]:
            accepted = orthographic_candidate(candidate, config)
            audit.append({"span_id": index, "text": candidate.text, "authorized": accepted})
            if accepted:
                allowed.append(replace(candidate))
        # Deterministic accepted formatting survives selector abstention.
        accepted_text = rich.spans[index].best
        if accepted_text != span.heard:
            picked = next((c for c in allowed if c.text == accepted_text), None)
            if picked is not None:
                allowed = [picked, *[c for c in allowed if c.text != accepted_text]]
        spans.append(replace(span, candidates=allowed))
    return replace(safe, spans=spans), audit


def matched_fusion(transcript, phones, ctx, config, **acoustic_functions):
    """The same context/config/semantic gate; only recognized phones differ."""
    began = time.perf_counter()
    rich = fuse(transcript, phones, ctx, config=config, **acoustic_functions)
    guarded, audit = guarded_candidates(rich, config)
    return guarded, audit, (time.perf_counter() - began) * 1000


def matched_choice(rich, ctx, model, config, *, phones: bool, **chat_options):
    safe, _ = guarded_candidates(rich, config)
    if phones:
        from contextvoice.phonetics import g2p, phone_distance

        return ConstrainedSpanDecoder(
            model,
            g2p=g2p,
            distance=phone_distance,
            max_phone_distance=config.max_phone_distance,
            min_phone_confidence=config.min_phone_confidence,
            min_phone_coverage=config.min_phone_coverage,
            **chat_options,
        ).decode(safe, ctx)
    return no_phone_choice(safe, ctx, model, preserve_accepted=True, **chat_options)


class ControlsChat:
    """Exact-request cache with a fixed tag/cap; offline by default."""

    def __init__(self, directory: Path, *, live: bool = False):
        self.directory, self.live = directory, live
        self.events = []
        directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, messages, **kwargs):
        from contextvoice.llm import ChatResult, chat

        if kwargs.get("tag") != TAG or kwargs.get("budget_usd") != BUDGET_USD:
            raise ValueError("controls require the fixed shared-client tag and $2 cap")
        if kwargs["model"].startswith("ollama/"):
            raise ValueError("controls replay does not authorize GPU model execution")
        key = canonical_digest([messages, kwargs])
        path = self.directory / f"{key}.json"
        if path.exists():
            envelope = strict_json(path.read_text(encoding="utf-8"))
            if envelope.get("request_sha256") != key:
                raise ValueError("chat cache request mismatch")
            record = envelope["response"]
            if envelope.get("response_sha256") != canonical_digest(record):
                raise ValueError("chat cache response mismatch")
            self.events.append(
                {"key": key, "cache_hit": True, "historical_network_ms": record["latency_ms"]}
            )
            return ChatResult(**record)
        if not self.live:
            raise FileNotFoundError("offline controls chat cache miss")
        result = chat(messages, **kwargs)
        record = asdict(result)
        path.write_text(
            json.dumps(
                {
                    "request_sha256": key,
                    "response_sha256": canonical_digest(record),
                    "response": record,
                },
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        self.events.append({"key": key, "cache_hit": False, "network_ms": result.latency_ms})
        return result
