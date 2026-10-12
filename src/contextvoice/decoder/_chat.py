"""Only bridge to shared llm.chat; offline callers inject a compatible function."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any


def strict_json(text: str) -> dict:
    """Reject prose, duplicate keys, NaN, arrays and markdown wrappers."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError("non-finite JSON constant")

    obj = json.loads(text, object_pairs_hook=pairs, parse_constant=invalid_constant)
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object")  # noqa: TRY004 -- malformed response schema.
    return obj


def context_payload(ctx, *, terms: int = 48) -> dict:
    if ctx is None:
        return {}
    return {
        "summary": ctx.summary[:1500],
        "snippets": [s[:600] for s in ctx.snippets[:4]],
        "terms": [t.text[:160] for t in ctx.top_terms(terms)],
    }


class DecoderChat:
    """Use the shared per-tag paid guard; hold gpu_lock for every local call."""

    def __init__(
        self,
        model: str = "ollama/qwen2.5:3b",
        *,
        chat_fn: Callable | None = None,
        budget_usd: float = 4.0,
        tag: str = "decoder",
    ):
        if not (math.isfinite(budget_usd) and 0 < budget_usd <= 4):
            raise ValueError("decoder budget must be in (0, 4]")
        self.model, self.chat_fn = model, chat_fn
        self.budget_usd = budget_usd
        if (
            not isinstance(tag, str)
            or not tag
            or len(tag) > 64
            or not all(c.isalnum() or c in "-_" for c in tag)
        ):
            raise ValueError("invalid decoder spend tag")
        self.tag = tag

    def __call__(self, messages: list[dict], *, max_tokens: int = 1024) -> Any:
        kwargs = {
            "model": self.model,
            "tag": self.tag,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "json_mode": True,
            "timeout": 60,
            "budget_usd": self.budget_usd,
        }
        if self.chat_fn is not None:
            # Injection is for offline tests; production must use the shared client.
            return self.chat_fn(messages, **kwargs)
        from contextvoice import llm
        from contextvoice.util import gpu_lock

        if self.model.startswith("ollama/"):
            with gpu_lock(timeout=30):
                return llm.chat(messages, **kwargs)

        return llm.chat(messages, **kwargs)


def decoder_spent_usd(ledger: Path | None = None, *, tag: str = "decoder") -> float:
    if ledger is None:
        from contextvoice.llm import LEDGER

        ledger = LEDGER
    if not ledger.exists():
        return 0.0
    total = 0.0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        try:
            row = strict_json(line)
            if row.get("tag") == tag:
                cost = float(row.get("cost_usd", 0))
                # Hardened shared ledger has positive reservations and signed
                # settlement/rejection adjustments. Their net is recorded spend.
                if not math.isfinite(cost):
                    raise ValueError("invalid ledger cost")
                total += cost
        except (ValueError, KeyError):
            # A partial/corrupt spend ledger cannot safely authorize more cloud calls.
            raise ValueError("invalid spend ledger") from None
    return max(0.0, total)
