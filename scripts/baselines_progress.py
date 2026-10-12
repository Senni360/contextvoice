"""Summarize flushed baseline rows, including incomplete runs, without model calls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from baselines_harness import d_path, summarize, utc_now


def update(root: Path) -> str:
    lines = [
        f"# Baselines real progress\n\nUpdated UTC: {utc_now()}",
        "\nPaid calls: 0. Spend: $0. LLM variants remain blocked.",
        "\n| Run / dataset / variant | Status | Done | Errors | WER | TermAcc | Attempted term recall | TermFA/utt | Fresh E2E mean ms | Fresh n | RTF |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in sorted(root.glob("*/report.json")):
        state = json.loads(report.read_text(encoding="utf-8"))["status"]
        for log in sorted(report.parent.glob("*.jsonl")):
            rows = []
            for line in log.read_text(encoding="utf-8").splitlines():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # A concurrently written final line is not complete yet.
            if not rows:
                continue
            s = summarize(rows)
            fresh = s["fresh_end_to_end_ms"]

            def fmt(value):
                return "—" if value is None else f"{value:.4f}"

            lines.append(
                f"| {report.parent.name}/{log.stem} | {state} | {len(rows)} | {s['failed']} | "
                f"{fmt(s['wer'])} | {fmt(s['term_acc'])} | "
                f"{fmt(s['attempted_target_recall_lower_bound'])} | {fmt(s['term_fa'])} | "
                f"{fmt(fresh['mean'])} | {fresh['count']} | {fmt(fresh['rtf'])} |"
            )
    flags = [
        Path("D:/contextvoice-data/runs") / worker / "gpu-complete.json"
        for worker in ("asr-gpu", "phonetics-real")
    ]
    lines.append("\nGPU gate: " + ", ".join(f"{p.parent.name}={p.exists()}" for p in flags))
    lines.append(
        "\nFresh timing includes preparation, any cold load/lock wait and cache persistence; "
        "cached rows have no fresh E2E. CPU runs are thread-limited and contend with TTS."
    )
    notes = root / "notes.md"
    if notes.is_file():
        lines.append("\n" + notes.read_text(encoding="utf-8"))
    result = "\n".join(lines) + "\n"
    (root / "progress.md").write_text(result, encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("D:/contextvoice-data/runs/baselines-real")
    )
    args = parser.parse_args()
    print(update(d_path(args.root)))
