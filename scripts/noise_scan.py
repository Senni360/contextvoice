"""DEV-only acoustic threshold sensitivity; never modifies a frozen TEST policy."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

from noise_protocol import (
    DEFAULT_DATASET,
    DEFAULT_OUTPUT,
    d_output,
    load_asr,
    load_dataset,
    load_phones,
    write_json,
)
from noise_replay import DEFAULT_POLICY, aggregate, frozen_backend, replay

from contextvoice.types import ContextBundle, Term


def dev_inputs(manifest, metadata, asr, phones):
    """Remove TEST before any trial construction or pipeline call."""
    selected = {uid: row for uid, row in manifest.items() if row["split"] == "dev"}
    return (
        selected,
        {uid: metadata[uid] for uid in selected},
        {uid: asr[uid] for uid in selected if uid in asr},
        {uid: phones[uid] for uid in selected if uid in phones},
    )


def scan(manifest, metadata, asr, phones, ctx, backend, frozen):
    manifest, metadata, asr, phones = dev_inputs(manifest, metadata, asr, phones)
    trials = []
    for index, (confidence, distance, score, coverage, gain) in enumerate(
        product((0.65, 0.45), (0.20, 0.10), (0.82, 0.88), (0.50, 0.75), (0.04, 0.08))
    ):
        config = replace(
            frozen,
            max_asr_confidence=confidence,
            max_phone_distance=distance,
            min_replace_score=score,
            min_phone_coverage=coverage,
            min_acoustic_gain=gain,
        )
        rows = replay(
            manifest, metadata, asr, phones, ctx, backend, config, split="dev", methods=("fusion",)
        )
        good = [r for r in rows if r["status"] == "ok"]
        # Every trial uses the same available DEV recordings; no failure dropping.
        trials.append(
            {
                "trial": index,
                "config": asdict(config),
                "summary": aggregate(good),
                "attempted_clips": len(rows),
                "missing_phone_clips": sum(r["status"] == "missing_phones" for r in rows),
                "failures": [r for r in rows if r["status"] not in ("ok", "missing_phones")],
                "low_confidence_words": sum(r["low_confidence_words"] for r in good),
            }
        )
    base = trials[0]
    informative = (
        base["summary"]["target_count"] > 0
        and base["low_confidence_words"] > 0
        and not base["failures"]
    )
    eligible = [
        t
        for t in trials
        if not t["failures"]
        and t["summary"]["negative_false_terms"] <= base["summary"]["negative_false_terms"]
        and t["summary"]["false_terms"] == base["summary"]["false_terms"]
        and t["summary"]["word_errors"] <= base["summary"]["word_errors"]
    ]
    selected = (
        max(eligible, key=lambda t: (t["summary"]["target_hits"], -t["trial"]))
        if informative and eligible
        else None
    )
    return {
        "phase": "dev",
        "development_ids": sorted(manifest),
        "test_pipeline_calls": 0,
        "grid_size": len(trials),
        "trials": trials,
        "selected_trial": selected["trial"] if selected else None,
        "selected_config": selected["config"] if selected else None,
        "deployment_policy_changed": False,
        "acoustic_thresholds_calibrated": bool(selected),
        "status": "DEV sensitivity only; selection requires separate freeze before further TEST inference"
        if selected
        else "pending: insufficient positive acoustic DEV evidence or no low-confidence opportunity; retain prior frozen settings",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument(
        "--phones", type=Path, default=Path("D:/runs/phonetics-real/controls-phones.jsonl")
    )
    parser.add_argument(
        "--fusion-source", type=Path, default=Path(__file__).parents[1] / "src/contextvoice/fusion"
    )
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "dev-acoustic-scan.json")
    args = parser.parse_args()
    manifest, metadata, _ = load_dataset(args.dataset)
    asr, provenance = load_asr(args.asr)
    if set(asr) - set(manifest):
        raise ValueError("unknown ASR IDs")
    for uid, row in asr.items():
        if row["audio_sha256"] and row["audio_sha256"] != metadata[uid]["audio_sha256"]:
            raise ValueError(f"{uid}: ASR/audio hash mismatch")
    phones = load_phones(args.phones, metadata)
    backend, frozen, policy = frozen_backend(args.fusion_source, args.policy, args.dataset)
    value = json.loads((args.dataset / "contexts/project.json").read_text(encoding="utf-8"))
    ctx = ContextBundle(
        [Term(**t) for t in value["terms"]], value.get("snippets", []), value.get("summary", "")
    )
    result = scan(manifest, metadata, asr, phones, ctx, backend, frozen)
    result.update(asr_provenance=provenance, policy_provenance=policy)
    write_json(d_output(args.output), result)
    print(
        json.dumps(
            {k: result[k] for k in ("grid_size", "selected_trial", "test_pipeline_calls", "status")}
        )
    )


if __name__ == "__main__":
    main()
