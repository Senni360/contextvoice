"""Payload-free speed summary and source-provenance audit; no model requests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("D:/contextvoice-data/sprint3-groups/C")


def stats(values):
    values = [float(v) for v in values if v is not None]
    return {"n": len(values), "p50_ms": float(np.percentile(values, 50)) if values else None,
            "p95_ms": float(np.percentile(values, 95)) if values else None}


def main():
    summaries = {}
    for folder in sorted((ROOT / "speed-recovery").glob("*")):
        if not folder.is_dir() or not (folder / "records.jsonl").exists():
            continue
        records = [json.loads(line) for line in (folder / "records.jsonl").read_text(encoding="utf8").splitlines()]
        policy = json.loads((folder / "policy.json").read_text(encoding="utf8"))
        if {r["id"] for r in records} != set(policy["ids"]):
            raise ValueError("incomplete_run")
        group = {}
        for cohort in {"all", *[r["cohort"] for r in records]}:
            rows = [r for r in records if cohort == "all" or r["cohort"] == cohort]
            calls = [call for r in rows for call in r["calls"]]
            metrics = {k: sum(r.get("metrics", {}).get(k, 0) for r in rows)
                       for k in ("target_hits", "target_count", "term_fa", "word_errors", "reference_words")}
            caches = [((c.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
                      for c in calls]
            group[cohort] = {"clips": len(rows), "valid": sum(r["status"] == "ok" for r in rows),
                "first_valid_parse": stats([r.get("client_latency_ms") for r in rows if r["status"] == "ok"]),
                "synchronous_return": stats([r.get("synchronous_return_ms") for r in rows]),
                "cache_metadata_calls": sum(c is not None for c in caches),
                "cache_hit_calls": sum(c is not None and c > 0 for c in caches),
                "paid_or_blocked_attempts": len(calls),
                "reported_cost_usd": sum(c.get("cost_usd", 0) for c in calls), **metrics}
        summaries[folder.name] = {"profile": policy["profile"], "params": policy["params"], "cohorts": group}
    transport = json.loads((ROOT / "speed/transport/metrics.json").read_text(encoding="utf8"))
    opus = {"clips": len(transport), "live_transport": "blocked_by_existing_WAV_only_guard",
            "total_original_wav_bytes": sum(r["original_wav_bytes"] for r in transport),
            "total_trimmed_wav_bytes": sum(r["trimmed_wav_bytes"] for r in transport),
            "total_opus_bytes": sum(r["opus_bytes"] for r in transport),
            "removed_audio_seconds": sum(r["removed_s"] for r in transport),
            "original_audio_seconds": sum(r["duration_s"] for r in transport),
            "opus_encoding": stats([r["opus_encode_ms"] for r in transport]),
            "opus_cpu": stats([r.get("opus_cpu_ms") for r in transport]),
            "silence_trim": stats([r["trim_ms"] for r in transport])}
    report = {"runs": summaries, "offline_opus": opus,
              "scope": "First validated parsed answer vs synchronous return including paid loser drain. File-backed Stop, composer delivery unmeasured."}
    (ROOT / "speed-recovery/summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - privacy boundary
        raise SystemExit("speed_summary_failed:" + type(error).__name__) from None
