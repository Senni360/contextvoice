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
        raise ValueError("expected JSON object")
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
    """Serialize decoder cloud calls and reserve a conservative per-call allowance.

    The reservation is a caller-supplied cost upper bound, not a price estimator.
    Successful calls debit at least the reservation; exceptions keep it debited.
    Ledger entries with tag=decoder are also counted, including previous rounds.
    Local Ollama calls always acquire the shared GPU lock.
    """

    def __init__(self, model: str = "ollama/qwen2.5:3b", *, chat_fn: Callable | None = None,
                 budget_usd: float = 4.0, reserve_usd: float = 0.25):
        if not (math.isfinite(budget_usd) and 0 < budget_usd <= 4):
            raise ValueError("decoder budget must be in (0, 4]")
        if not (math.isfinite(reserve_usd) and 0 < reserve_usd <= budget_usd):
            raise ValueError("reservation must be in (0, budget]")
        self.model, self.chat_fn = model, chat_fn
        self.budget_usd, self.reserve_usd = budget_usd, reserve_usd

    def __call__(self, messages: list[dict], *, max_tokens: int = 1024) -> Any:
        kwargs = dict(model=self.model, tag="decoder", temperature=0.0,
                      max_tokens=max_tokens, json_mode=True, timeout=60)
        if self.chat_fn is not None:
            # Injection is for offline tests; production must use the shared client.
            return self.chat_fn(messages, **kwargs)
        from contextvoice import llm
        from contextvoice.util import gpu_lock

        if self.model.startswith("ollama/"):
            with gpu_lock(timeout=30):
                return llm.chat(messages, **kwargs)

        from filelock import FileLock
        from contextvoice.config import LOCKS_DIR, RUNS_DIR

        state_path = RUNS_DIR / "decoder" / "budget.json"
        state_path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(LOCKS_DIR / "decoder-budget.lock"), timeout=30):
            charged = _read_charge(state_path)
            actual = decoder_spent_usd(llm.LEDGER)
            charged = max(charged, actual)
            if charged + self.reserve_usd > self.budget_usd + 1e-9:
                raise RuntimeError("decoder cloud budget exhausted")
            reserved = charged + self.reserve_usd
            state_path.write_text(json.dumps({"charged_usd": reserved}), encoding="utf-8")
            result = llm.chat(messages, **kwargs)
            cost = float(result.cost_usd)
            if not math.isfinite(cost) or cost < 0:
                raise ValueError("invalid cloud cost")
            state_path.write_text(json.dumps({
                "charged_usd": charged + max(self.reserve_usd, cost)
            }), encoding="utf-8")
            return result


def _read_charge(path: Path) -> float:
    if not path.exists():
        return 0.0
    value = float(strict_json(path.read_text(encoding="utf-8"))["charged_usd"])
    if not math.isfinite(value) or value < 0:
        raise ValueError("invalid budget state")
    return value


def decoder_spent_usd(ledger: Path | None = None) -> float:
    if ledger is None:
        from contextvoice.llm import LEDGER
        ledger = LEDGER
    if not ledger.exists():
        return 0.0
    total = 0.0
    for line in ledger.read_text(encoding="utf-8").splitlines():
        try:
            row = strict_json(line)
            if row.get("tag") == "decoder":
                cost = float(row.get("cost_usd", 0))
                if not math.isfinite(cost) or cost < 0:
                    raise ValueError("invalid ledger cost")
                total += cost
        except (ValueError, KeyError):
            # A partial/corrupt spend ledger cannot safely authorize more cloud calls.
            raise ValueError("invalid spend ledger") from None
    return total
