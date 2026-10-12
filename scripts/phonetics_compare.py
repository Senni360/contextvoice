"""Compare saved acoustic token streams across runtimes without any references."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from contextvoice.config import RUNS_DIR
from contextvoice.phonetics.diagnostics import phone_error_counts


def compare(a: dict, b: dict) -> dict:
    if a["id"] != b["id"] or a["audio_sha256"] != b["audio_sha256"]:
        raise ValueError("paired outputs must have the same utterance ID and audio SHA-256")
    aa = a["phones"]["phones"]
    bb = b["phones"]["phones"]
    same = [p["symbol"] for p in aa] == [p["symbol"] for p in bb]
    result = {
        "id": a["id"],
        "audio_sha256": a["audio_sha256"],
        "raw_tokens_identical": same,
        "counts": phone_error_counts([p["symbol"] for p in aa], [p["symbol"] for p in bb]),
        "a_latency_ms": a["phones"]["latency_ms"],
        "b_latency_ms": b["phones"]["latency_ms"],
    }
    if same and aa:
        result["max_run_boundary_shift_s"] = max(
            abs(x[key] - y[key]) for x, y in zip(aa, bb, strict=True) for key in ("start", "end")
        )
    return result


def main():
    root = RUNS_DIR / "phonetics-real"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, default=root / "cpu-onnx")
    parser.add_argument("--b", type=Path, default=root / "cuda")
    parser.add_argument("--output", type=Path, default=root / "onnx-torch-parity.json")
    args = parser.parse_args()
    pairs = []
    for b_path in sorted((args.b / "phones").glob("*.json")):
        a_path = args.a / "phones" / b_path.name
        if a_path.exists():
            pairs.append(
                compare(
                    json.loads(a_path.read_text(encoding="utf-8")),
                    json.loads(b_path.read_text(encoding="utf-8")),
                )
            )
    if not pairs:
        parser.error("no matching audio-hash-verified output pairs")
    edits = sum(p["counts"]["edits"] for p in pairs)
    reference_phones = sum(p["counts"]["reference_phones"] for p in pairs)
    result = {
        "a": str(args.a),
        "b": str(args.b),
        "pairs": len(pairs),
        "raw_identical_clips": sum(p["raw_tokens_identical"] for p in pairs),
        "token_edits": edits,
        "a_phone_units": reference_phones,
        "token_drift": edits / reference_phones if reference_phones else None,
        "results": pairs,
        "note": "Runtime/export token drift on identical real audio; no text references used.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
