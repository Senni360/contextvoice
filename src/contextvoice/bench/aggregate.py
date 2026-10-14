"""Pool row-level metrics the same way sprint 2 reports do (micro WER, pooled TermAcc)."""

from __future__ import annotations

import math
from collections.abc import Iterable


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def latency_stats(values: Iterable[float | int | None]) -> dict:
    samples = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not samples:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    return {
        "count": len(samples),
        "mean_ms": sum(samples) / len(samples),
        "p50_ms": percentile(samples, 0.5),
        "p95_ms": percentile(samples, 0.95),
    }


def summarize_rows(rows: list[dict], *, latency_key: str = "latency_ms") -> dict:
    """Aggregate successful term-scoring rows."""
    ok = [r for r in rows if r.get("status", "ok") == "ok"]
    hits = sum(r["metrics"]["target_hits"] for r in ok)
    targets = sum(r["metrics"]["target_count"] for r in ok)
    errors = sum(r["metrics"]["word_errors"] for r in ok)
    words = sum(r["metrics"]["reference_words"] for r in ok)
    fa_rows = [r for r in ok if r["metrics"].get("term_fa") is not None]
    fa = sum(r["metrics"]["term_fa"] for r in fa_rows)
    return {
        "attempted": len(rows),
        "successful": len(ok),
        "failed": len(rows) - len(ok),
        "target_hits": hits,
        "target_count": targets,
        "term_acc": hits / targets if targets else None,
        "term_fa_total": fa if fa_rows else None,
        "term_fa_scored_rows": len(fa_rows),
        "term_fa_unknown_rows": len(ok) - len(fa_rows),
        "word_errors": errors,
        "reference_words": words,
        "wer_micro": errors / words if words else None,
        "latency_ms": latency_stats(r.get(latency_key) for r in ok),
        "latency_key": latency_key,
    }
