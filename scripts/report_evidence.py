"""Read-only local report inventory. No model, audio, network or inference calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path


RUN_NAMES = (
    "baselines-real", "fusion-acoustic", "fusion-calibration", "decoder-real",
    "decoder-controls", "resolver-controls", "resolver-models", "context-ablation",
    "runtime-install", "performance-gpu", "warm-http",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def fmt(value) -> str:
    return "unmeasured" if value is None else f"{value:.2f}"


def timing(value: dict) -> str:
    return f"{fmt(value.get('p50'))}/{fmt(value.get('p95'))}; n={value.get('count', 0)}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    if args.output.drive.upper() != "D:":
        parser.error("inventory JSON output must be on D:")
    root = Path("D:/contextvoice-data/runs")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    inventory = []
    for base in [*(root / name for name in RUN_NAMES), Path("D:/runs")]:
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            parts = path.relative_to(base).parts
            if len(parts) > 3 or any(
                any(token in part.lower() for token in ("pytest", "cache", "snapshot", ".phones", "test_", "contexts"))
                for part in parts[:-1]
            ):
                continue
            if path.is_file() and path.suffix in (".json", ".jsonl", ".md", ".log"):
                inventory.append({"path": path.as_posix(), "sha256": digest(path),
                                  "bytes": path.stat().st_size,
                                  "modified": datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")})
    baseline_rows = []
    for path in sorted((root / "baselines-real").glob("*/report.json")):
        data = read_json(path)
        if data.get("kind") != "baseline_run":
            continue
        for result in data.get("results", []):
            summary = result["summary"]
            baseline_rows.append({"run": path.parent.name, "report": path.as_posix(),
                                  "report_sha256": digest(path), "status": data.get("status"),
                                  "dataset": result["dataset"], "variant": result["variant"],
                                  "records": result.get("records"), "summary": summary,
                                  "config": data.get("metadata", {}).get("config", {}),
                                  "metadata": data.get("metadata", {}),
                                  "selection": data.get("plan", {}).get("datasets", [])})
    from contextvoice.llm import spent_usd
    spend = spent_usd()
    payload = {"captured_at": now, "policy": "read-only local artifacts; $0; no inference/network",
               "authoritative_spent_usd": spend, "inventory": inventory, "baselines": baseline_rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Report evidence inventory", "", f"Captured **{now}**. Active sprint; snapshots can change.", "",
             f"Authoritative shared `contextvoice.llm.spent_usd()` = **${spend:.8f}** (charges plus unresolved reservations); report worker $0.", "",
             f"Full configs, selections, model/dependency/source hashes and file inventory: `{args.output.as_posix()}`.",
             f"Snapshot SHA256: `{digest(args.output)}`. This is a local inventory, not independent execution certification.", "",
             "## Baseline measurements", "", "Every available measured dataset/variant is retained, including partial runs and failures. Rows from different revisions/backends must not be pooled. Hits/count uses successful target occurrences; attempted target count retains failed targets. WER is micro word errors/reference words. FA is total distinct false context terms per utterance, including inherited ASR terms; old rows without full context snapshots cannot prove FA completeness. F = fresh pipeline wall; R = current cached/mixed replay wall. Historical ASR/phone times stay in JSON and are not fresh latency. Milliseconds p50/p95 with actual sample count; no stage medians are summed.", "",
             "| Run / dataset / variant | State | Success/attempt; failed | Terms; attempted targets | FA count / per utterance | Micro WER | F p50/p95; n | R p50/p95; n |", "|---|---|---:|---:|---:|---:|---|---|"]
    for row in baseline_rows:
        s = row["summary"]
        fresh = s.get("fresh_end_to_end_ms", {})
        replay = s.get("pipeline_wall_ms", {}) if s.get("cache_replay_utterances", 0) else {}
        terms = f"{s.get('target_hits')}/{s.get('target_count')}; {s.get('attempted_target_count')}" if s.get("target_count") else f"N/A (0 targets); {s.get('attempted_target_count')}"
        fa = "unmeasured" if s.get("term_fa") is None else f"{s['term_fa']:.4f}"
        lines.append(f"| {row['run']} / {row['dataset']} / {row['variant']} | {row['status']} | {s.get('succeeded')}/{s.get('attempted')}; {s.get('failed')} | {terms} | {s.get('term_fa_count')} / {fa} | {s.get('word_errors')}/{s.get('reference_words')} | {timing(fresh)} | {timing(replay)} |")
    lines.extend(["", "## Artifact fingerprints", "", "Missing result directories and empty directories establish no measurement. Cache/test artifacts are excluded from this compact index; producer reports preserve their original provenance. Historical `D:/runs` files remain separately named and are not promoted over newer source reports.", "", "| Artifact | Bytes | Modified | SHA256 |", "|---|---:|---|---|"])
    for item in inventory:
        lines.append(f"| `{item['path']}` | {item['bytes']} | {item['modified']} | `{item['sha256']}` |")
    args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"captured_at": now, "files": len(inventory), "baseline_measurements": len(baseline_rows), "spent_usd": spend}))


if __name__ == "__main__":
    main()
