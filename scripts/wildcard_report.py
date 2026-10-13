"""Re-score saved wildcard results and paired baselines; no calls or inference."""

from __future__ import annotations

import importlib.metadata
import json
from pathlib import Path

from wildcard_s2 import (
    DATA,
    RUN,
    baseline,
    cloud,
    digest,
    items,
    read,
    score,
    stats,
    summarize,
    write,
)


def summarize_baselines(split):
    local, clouds = baseline(split), cloud(split)
    groups = {"raw": [], "candidate_luna": [], "gemini": []}
    for item, raw in items(split):
        for name, text, ms in (
            ("raw", raw["heard_text"], raw["timings_ms"]["asr"]),
            (
                "candidate_luna",
                local[item["id"]]["text"],
                local[item["id"]]["timings_ms"]["processing"],
            ),
        ):
            groups[name].append(score(item, raw, text, status="ok", latency_ms=ms))
        if item["id"] in clouds:
            saved = clouds[item["id"]]
            groups["gemini"].append(
                score(
                    item,
                    raw,
                    saved["heard_text"],
                    status=saved["status"],
                    latency_ms=saved["timings_ms"]["asr"],
                )
            )
    return {name: summarize(rows) for name, rows in groups.items()}


def paired_changes(rows, split):
    from contextvoice.eval.metrics import contains_term

    source = {item["id"]: (item, raw) for item, raw in items(split)}
    local = baseline(split)
    out = {}
    for name in ("raw", "candidate_luna"):
        totals = {
            "target_gains": 0,
            "target_losses": 0,
            "new_false_terms": 0,
            "removed_false_terms": 0,
            "word_errors_delta": 0,
        }
        for row in rows:
            item, raw = source[row["id"]]
            if raw["cohort"] != "lexical":
                continue
            previous = raw["heard_text"] if name == "raw" else local[row["id"]]["text"]
            before = score(item, raw, previous)["metrics"]
            after = row["metrics"]
            totals["target_gains"] += sum(
                contains_term(row["text"], t) and not contains_term(previous, t)
                for t in item["target_terms"]
            )
            totals["target_losses"] += sum(
                contains_term(previous, t) and not contains_term(row["text"], t)
                for t in item["target_terms"]
            )
            totals["new_false_terms"] += len(set(after["false_terms"]) - set(before["false_terms"]))
            totals["removed_false_terms"] += len(
                set(before["false_terms"]) - set(after["false_terms"])
            )
            totals["word_errors_delta"] += after["word_errors"] - before["word_errors"]
        out[name] = totals
    return out


def main():
    report = {
        "datasets": {},
        "scope": "balanced seen-source ASR-error-conditioned technical stress replay",
        "source_sha256_lf_normalized": digest(Path(__file__)),
        "packages": {},
    }
    for package in ("faster-whisper", "ctranslate2", "onnx-asr", "onnxruntime-gpu", "torch"):
        try:
            report["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][package] = "not installed"
    for split in ("dev", "test"):
        report["datasets"][split] = {"baseline": summarize_baselines(split), "experiments": {}}
        for path in sorted(RUN.glob(f"{split}-*.jsonl")):
            if path.name.endswith("acoustic.jsonl"):
                continue
            rows = read(path)
            if not rows or "metrics" not in rows[0]:
                continue
            verified = []
            source = {item["id"]: (item, raw) for item, raw in items(split)}
            for row in rows:
                item, raw = source[row["id"]]
                metric = score(item, raw, row["text"])["metrics"]
                if metric != row["metrics"]:
                    raise ValueError("saved metric mismatch")
                verified.append({**row, "metrics": metric})
            report["datasets"][split]["experiments"][path.stem] = {
                "sha256_lf_normalized": digest(path),
                "results": summarize(verified),
                "paired_changes": paired_changes(verified, split),
            }
            if path.stem.endswith("gate"):
                freeze = json.loads((RUN / "freeze.json").read_text())
                threshold = freeze["gate_threshold"]
                entry = report["datasets"][split]["experiments"][path.stem]
                entry["cloud_available_routed"] = sum(r["cloud"] for r in rows)
                entry["cloud_requested"] = sum(r["disagreement"] >= threshold for r in rows)
                entry["missing_cloud_controls"] = sum(
                    r["disagreement"] >= threshold and not r["cloud"] for r in rows
                )
                entry["latency_scope"] = (
                    "cached output replay; zero latency fields are unmeasured sentinels"
                )
                entry["control_scope"] = (
                    "no cloud controls available; missing outputs fall back to local, not cloud safety evidence"
                )
                raw_by_id = {item["id"]: raw for item, raw in items(split)}
                composed = [
                    raw_by_id[r["id"]]["timings_ms"]["asr"]
                    + r["parakeet_ms"]
                    + r["source_latency"].get("asr", r["source_latency"].get("processing", 0))
                    for r in rows
                    if r["cohort"] == "lexical"
                ]
                entry["historical_stage_sum_ms"] = stats(composed)
                entry["historical_stage_sum_scope"] = (
                    "sum of separate recorded stages; not a fresh E2E measurement"
                )
            else:
                report["datasets"][split]["experiments"][path.stem]["latency_scope"] = (
                    "CPU vote replay; fresh Parakeet excluded"
                    if path.stem.endswith("vote")
                    else "fresh text-LLM client incl network/spend-lock wait; saved ASR/context preparation excluded"
                )
        acoustic_path = RUN / f"{split}-acoustic.jsonl"
        if acoustic_path.exists():
            acoustic = read(acoustic_path)
            report["datasets"][split]["acoustics"] = {
                "rows": len(acoustic),
                "sha256_lf_normalized": digest(acoustic_path),
                "parakeet_ms": stats([r["parakeet"]["latency_ms"] for r in acoustic]),
                "beam_ms": stats(
                    [r["nbest"]["latency_ms"] for r in acoustic if r["nbest"] is not None]
                ),
                "unique_beam_counts": sorted(
                    {len(r["nbest"]["nbest"]) for r in acoustic if r["nbest"] is not None}
                ),
            }
    ledger = read(Path("D:/contextvoice-data/runs/spend.jsonl"))
    report["spend_usd_including_reservations"] = sum(
        r.get("cost_usd", 0) for r in ledger if r.get("tag") == "s2-x-wildcard"
    )
    report["input_sha256_lf_normalized"] = {
        name: digest(DATA / name)
        for name in (
            "manifest.jsonl",
            "hypotheses.jsonl",
            "fa-inventory.jsonl",
            "source-assignment.json",
        )
    }
    write(RUN / "audit.json", report)
    for split, dataset in report["datasets"].items():
        print(split)
        for name, summary in dataset["baseline"].items():
            print(name, json.dumps(summary["lexical"]))
        for name, entry in dataset["experiments"].items():
            print(name, json.dumps(entry["results"]["lexical"]))
    print("tag spend:", report["spend_usd_including_reservations"])


if __name__ == "__main__":
    main()
