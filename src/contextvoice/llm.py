"""BYOK chat client for OpenRouter (cloud) and Ollama (local), with a hard spend guard.

Every OpenRouter call is appended to RUNS_DIR/spend.jsonl. Calls are refused once the
ledger total reaches OPENROUTER_BUDGET_USD, so parallel workers cannot overspend.
"""

from __future__ import annotations

import json
import math
import os
import time
import uuid
from dataclasses import dataclass

import httpx
from filelock import FileLock

from .config import LOCKS_DIR, OPENROUTER_BUDGET_USD, RUNS_DIR, secret

LEDGER = RUNS_DIR / "spend.jsonl"
_LEDGER_LOCK = FileLock(str(LOCKS_DIR / "spend.lock"))

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class ChatResult:
    text: str
    model: str
    cost_usd: float
    latency_ms: float
    usage: dict


def spent_usd() -> float:
    """Recorded spend, including conservative reservations for unresolved calls."""
    with _LEDGER_LOCK:
        return _spent_unlocked()


def _spent_unlocked(tag: str | None = None) -> float:
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            cost = float(row.get("cost_usd", 0))
            if not math.isfinite(cost):
                raise ValueError("non-finite cost")
            if tag is None or row.get("tag") == tag:
                total += cost
        except (ValueError, json.JSONDecodeError):
            raise BudgetExceeded("Spend ledger is corrupt; refusing untracked paid calls") from None
    return max(0.0, total)


def _append(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"t": time.time(), **entry}) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _pricing(model: str) -> dict[str, float]:
    """Fetch public text-model prices; refuse unknown/dynamic router pricing."""
    cache = RUNS_DIR / "openrouter-pricing.json"
    models = []
    if cache.exists() and time.time() - cache.stat().st_mtime < 3600:
        try:
            models = json.loads(cache.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pass
    if not models:
        response = httpx.get("https://openrouter.ai/api/v1/models", timeout=30)
        response.raise_for_status()
        models = response.json()["data"]
        # This contains public metadata only, never keys or prompt text.
        cache.write_text(json.dumps(models), encoding="utf-8")
    match = next((row for row in models if row.get("id") == model), None)
    if match is None or model.startswith("openrouter/"):
        raise BudgetExceeded(f"No fixed, known model pricing for {model}")
    prices = {key: float(match["pricing"].get(key, 0)) for key in ("prompt", "completion", "request")}
    if any(not math.isfinite(value) or value < 0 for value in prices.values()):
        raise BudgetExceeded("Invalid model pricing")
    return prices


def chat(
    messages: list[dict],
    model: str,
    *,
    tag: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    json_mode: bool = False,
    timeout: float = 120,
    budget_usd: float | None = None,
) -> ChatResult:
    """model: "ollama/<name>" for local, anything else is an OpenRouter model id.

    tag: short label for the ledger, e.g. "synth-data" or "decoder-exp3".
    """
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if not messages or any(not isinstance(m.get("content"), str) for m in messages):
        raise ValueError("chat supports nonempty text-only messages")
    if budget_usd is not None and (not math.isfinite(budget_usd) or budget_usd < 0):
        raise ValueError("budget_usd must be finite and nonnegative")
    if model.startswith("ollama/"):
        return _ollama(messages, model.removeprefix("ollama/"), temperature, max_tokens, json_mode, timeout)

    key = secret("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY missing from .env")
    if not math.isfinite(OPENROUTER_BUDGET_USD) or OPENROUTER_BUDGET_USD < 0:
        raise BudgetExceeded("Global budget must be finite and nonnegative")
    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    # Serialize paid calls across processes. Reserve before dispatch so a timeout or
    # process crash cannot turn possibly billed work into zero recorded spend.
    t0 = time.perf_counter()
    with _LEDGER_LOCK:
        prices = _pricing(model)
        # UTF-8 bytes give a conservative text-token bound, plus framing overhead.
        input_bound = len(json.dumps(messages, ensure_ascii=False).encode("utf-8")) + 1024
        reserve = 2 * (input_bound * prices["prompt"] + max_tokens * prices["completion"] + prices["request"])
        if _spent_unlocked() + reserve > OPENROUTER_BUDGET_USD:
            raise BudgetExceeded(f"OpenRouter budget ${OPENROUTER_BUDGET_USD} would be exceeded")
        if budget_usd is not None and _spent_unlocked(tag) + reserve > budget_usd:
            raise BudgetExceeded(f"Tag {tag} budget ${budget_usd} would be exceeded")
        body["provider"] = {"max_price": {
            "prompt": prices["prompt"] * 2_000_000,
            "completion": prices["completion"] * 2_000_000,
            "request": prices["request"] * 2,
        }}
        request_id = uuid.uuid4().hex
        common = {"tag": tag, "model": model, "request_id": request_id}
        _append({**common, "status": "reserved", "cost_usd": reserve})
        try:
            r = httpx.post(
                OPENROUTER_URL,
                headers={"Authorization": f"Bearer {key}", "X-Title": "ContextVoice"},
                json=body,
                timeout=timeout,
            )
            r.raise_for_status()
            data = r.json()
        except httpx.HTTPStatusError as exc:
            # Explicit rejected requests have no generated output. Transport errors
            # remain reserved because the server may already have completed work.
            if 400 <= exc.response.status_code < 500:
                _append({**common, "status": "rejected", "cost_usd": -reserve})
            raise
        usage = data.get("usage") or {}
        reported = usage.get("cost")
        cost = reserve if reported is None else float(reported)
        if not math.isfinite(cost) or cost < 0:
            raise BudgetExceeded("Invalid provider cost; reservation retained")
        _append({**common, "status": "settled", "cost_usd": cost - reserve,
                 "actual_cost_usd": cost, "estimated": reported is None, "usage": usage})
    ms = (time.perf_counter() - t0) * 1000
    choices = data.get("choices") or []
    if not choices or choices[0].get("finish_reason") == "error" or choices[0].get("error"):
        raise RuntimeError("LLM provider failed during generation; partial output discarded")
    text = choices[0].get("message", {}).get("content") or ""
    if not isinstance(text, str):
        raise RuntimeError("LLM provider returned unsupported non-text content")
    return ChatResult(text=text, model=data.get("model", model), cost_usd=cost, latency_ms=ms, usage=usage)


def _ollama(messages, model, temperature, max_tokens, json_mode, timeout) -> ChatResult:
    body: dict = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }
    if json_mode:
        body["format"] = "json"
    t0 = time.perf_counter()
    r = httpx.post(OLLAMA_URL, json=body, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    return ChatResult(
        text=data["message"]["content"],
        model=f"ollama/{model}",
        cost_usd=0.0,
        latency_ms=(time.perf_counter() - t0) * 1000,
        usage={k: data.get(k) for k in ("prompt_eval_count", "eval_count")},
    )
