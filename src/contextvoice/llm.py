"""BYOK chat client for OpenRouter (cloud) and Ollama (local), with a hard spend guard.

Every OpenRouter call is appended to RUNS_DIR/spend.jsonl. Calls are refused once the
ledger total reaches OPENROUTER_BUDGET_USD, so parallel workers cannot overspend.
"""

from __future__ import annotations

import json
import time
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
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        try:
            total += float(json.loads(line).get("cost_usd", 0))
        except (ValueError, json.JSONDecodeError):
            continue
    return total


def chat(
    messages: list[dict],
    model: str,
    *,
    tag: str,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    json_mode: bool = False,
    timeout: float = 120,
) -> ChatResult:
    """model: "ollama/<name>" for local, anything else is an OpenRouter model id.

    tag: short label for the ledger, e.g. "synth-data" or "decoder-exp3".
    """
    if model.startswith("ollama/"):
        return _ollama(messages, model.removeprefix("ollama/"), temperature, max_tokens, json_mode, timeout)

    key = secret("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY missing from .env")
    with _LEDGER_LOCK:
        if spent_usd() >= OPENROUTER_BUDGET_USD:
            raise BudgetExceeded(f"OpenRouter budget ${OPENROUTER_BUDGET_USD} reached")

    body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "usage": {"include": True},
    }
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    t0 = time.perf_counter()
    r = httpx.post(
        OPENROUTER_URL,
        headers={"Authorization": f"Bearer {key}", "X-Title": "ContextVoice"},
        json=body,
        timeout=timeout,
    )
    r.raise_for_status()
    data = r.json()
    ms = (time.perf_counter() - t0) * 1000
    usage = data.get("usage") or {}
    cost = float(usage.get("cost") or 0.0)
    with _LEDGER_LOCK, LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), "tag": tag, "model": model, "cost_usd": cost,
                            "usage": usage}) + "\n")
    text = data["choices"][0]["message"].get("content") or ""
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
