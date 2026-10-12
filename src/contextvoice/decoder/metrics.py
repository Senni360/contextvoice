"""Decoder reports use the shared evaluator's exact term and Unicode WER policy."""

import statistics

from contextvoice.eval.metrics import score_text


def summarize(rows, field):
    scores = [
        score_text(r["reference"], r[field]["text"], r["target_terms"], r["context_terms"])
        for r in rows
    ]
    hits = sum(s.target_hits for s in scores)
    targets = sum(s.target_count for s in scores)
    errors = sum(s.word_errors for s in scores)
    words = sum(s.reference_words for s in scores)
    false = sum(s.term_fa for s in scores)
    events = [e for r in rows for e in r[field].get("chat_events", [])]
    unique = {e["key"]: e.get("network_ms", e.get("historical_network_ms")) for e in events}
    return {
        "utterances": len(rows),
        "term_hits": hits,
        "term_targets": targets,
        "term_accuracy": hits / targets if targets else None,
        "false_terms": false,
        "term_fa_per_utterance": false / len(rows) if rows else None,
        "word_errors": errors,
        "reference_words": words,
        "wer": errors / words if words else None,
        "median_stage_latency_ms": statistics.median(r[field].get("latency_ms", 0) for r in rows)
        if rows
        else None,
        "llm_requests": len(events),
        "cached_llm_requests": sum(e["cache_hit"] for e in events),
        "unique_recorded_model_calls": len(unique),
        "historical_network_p50_ms": statistics.median(unique.values()) if unique else None,
    }
