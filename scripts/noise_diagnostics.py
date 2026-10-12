"""Clean/noise disagreement between actual cached recognized phone streams.

This diagnostic uses neither written truth nor reference G2P. It does not
establish phoneme accuracy, because clean recognizer output is not ground truth.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from noise_protocol import (
    DEFAULT_DATASET,
    DEFAULT_OUTPUT,
    d_output,
    load_dataset,
    load_phones,
    sha256,
    write_json,
)
from noise_replay import confidence

from contextvoice.eval.metrics import edit_distance
from contextvoice.phonetics import phone_distance
from contextvoice.phonetics.phones import phone_symbols


def stream_disagreement(clean, noisy):
    clean_units = phone_symbols([p["symbol"] for p in clean["phones"]["phones"]])
    noise_units = phone_symbols([p["symbol"] for p in noisy["phones"]["phones"]])
    if not clean_units:
        raise ValueError("empty clean phone stream is not a comparison reference")
    return {
        "clean_units": len(clean_units),
        "noise_units": len(noise_units),
        "unit_edits": edit_distance(list(clean_units), list(noise_units)),
        "normalized_weighted_distance": phone_distance(clean_units, noise_units),
        "clean_confidence": confidence(clean["phones"]["phones"]),
        "noise_confidence": confidence(noisy["phones"]["phones"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument(
        "--phones", type=Path, default=Path("D:/runs/phonetics-real/controls-phones.jsonl")
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT / "phone-stream-diagnostic.json"
    )
    args = parser.parse_args()
    _, metadata, groups = load_dataset(args.dataset)
    phones = load_phones(args.phones, metadata)
    rows = []
    for gid, pair in groups.items():
        if set(pair.values()) <= phones.keys():
            clean, noisy = (phones[pair[c]] for c in ("clean", "noise"))
            if any(
                clean[k] != noisy[k]
                for k in ("model_id", "model_revision", "model_sha256", "device", "config")
            ):
                raise ValueError(f"{gid}: paired phone producer configurations differ")
            meta = metadata[pair["clean"]]
            rows.append(
                {
                    "group_id": gid,
                    "family": meta["family"],
                    "voice": meta["voice"],
                    "split": meta["split"],
                    **stream_disagreement(clean, noisy),
                }
            )
    numbers = np.array([[r["unit_edits"], r["clean_units"]] for r in rows], dtype=float)
    total = numbers.sum(axis=0) if len(rows) else (0, 0)
    ci = None
    if len(rows):
        rng = np.random.default_rng(20261012)
        draws = numbers[rng.integers(0, len(rows), size=(2000, len(rows)))].sum(axis=1)
        ci = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]).tolist()
    result = {
        "kind": "recognized_stream_stability_not_ground_truth_PER",
        "pairs": len(rows),
        "phone_cache_sha256": sha256(args.phones),
        "clean_units": int(total[1]),
        "unit_edits": int(total[0]),
        "unit_disagreement_per_clean_unit": float(total[0] / total[1]) if total[1] else None,
        "group_bootstrap_ci95": ci,
        "bootstrap_draws": 2000,
        "seed": 20261012,
        "reference_G2P_used": False,
        "new_phone_inference": 0,
        "rows": rows,
    }
    write_json(d_output(args.output), result)
    print(
        {
            k: result[k]
            for k in ("pairs", "clean_units", "unit_edits", "unit_disagreement_per_clean_unit")
        }
    )


if __name__ == "__main__":
    main()
