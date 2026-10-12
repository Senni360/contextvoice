"""Summarize the completed GPU episode offline, preserving every run's provenance."""

from __future__ import annotations

import json
from pathlib import Path

from performance_protocol import percentile, summarize

ROOT = Path("D:/contextvoice-data/runs/performance-gpu")


def main():
    marker = json.loads((ROOT / "gpu-complete.json").read_text(encoding="utf-8"))
    reports = {}
    for path in sorted(ROOT.glob("*-dev12.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        records = report["records"]
        by_context = summarize([{**row, "phase": "all_requests"} for row in records])
        # First process loaded the instrumentation before the snapshot fix.
        valid_events = path.name != "whisper-app-pipeline-dev12.json"
        lifetimes = {}
        if valid_events:
            for operation in ("_load_backend", "_release"):
                values = [
                    event["wall_ms"]
                    for row in records
                    for event in row["model_state_after_request"]["lifetime_events"]
                    if event["operation"] == operation
                ]
                lifetimes[operation] = {
                    "count": len(values),
                    "p50_ms": percentile(values, 0.5),
                    "p95_ms": percentile(values, 0.95),
                    "first_ms": values[0] if values else None,
                }
        samples = report["memory"]["samples"]
        gpu_samples = [
            item["used_mib"] for sample in samples for item in sample.get("device_wide_gpu", [])
        ]
        reports[path.stem] = {
            "status": report["status"],
            "revision": report["revision"],
            "settings": report["settings"],
            "engine_settings": report["engine_settings"],
            "unique_clips": len({r["id"] for r in records}),
            "all_contexts_complete": all(
                len([r for r in records if r["context_mode"] == mode]) == 12
                for mode in ["fresh", "cached"]
            ),
            "all_requests": by_context,
            "phases": report["summary"],
            "lifetime_events_valid": valid_events,
            "lifetime": lifetimes,
            "model_session_load_ms": report.get("model_session_load_ms"),
            "health_ready_ms": report.get("health_ready_ms"),
            "external_process_wall_ms": report.get("external_process_wall_ms"),
            "release": report.get("release"),
            "worker_closed": report.get("worker_closed"),
            "memory": {
                "sampled_peak_rss_mib": report["memory"]["sampled_peak_rss_bytes"] / 2**20,
                "windows_peak_rss_mib": max(s["peak_rss_bytes"] or 0 for s in samples) / 2**20,
                "final_rss_mib": samples[-1]["rss_bytes"] / 2**20,
                "device_wide_baseline_mib": gpu_samples[0] if gpu_samples else None,
                "device_wide_peak_mib": max(gpu_samples) if gpu_samples else None,
                "device_wide_post_release_mib": gpu_samples[-1] if gpu_samples else None,
                "sampling_errors": report["memory"]["errors"],
            },
        }
    summary = {
        "episode": marker,
        "reports": reports,
        "cost_usd": 0,
        "release_established": False,
        "limits": [
            "12 synthetic DEV clips; no TEST",
            "no numerical quality threshold",
            "fusion disabled plain smoke, hints OFF",
            "device-wide GPU memory includes baseline/desktop processes",
            "first Whisper Pipeline lifetime detail invalid; wall/quality valid",
            "later main revisions not inferred from these measured hashes",
        ],
    }
    destination = ROOT / "summary.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
