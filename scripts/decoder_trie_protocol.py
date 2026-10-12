"""Controlled PyTorch tiny.en trie-vs-zero experiment, independent of CT2 scores.

Downloading is dependency-free. CPU execution requires the completed shared
environment; CUDA execution additionally requires explicit lead scheduling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from dataclasses import asdict
from pathlib import Path

from decoder_evaluate import load_context, read_jsonl

from contextvoice.decoder.metrics import summarize
from contextvoice.decoder.whisper_adapter import WhisperLogitsAdapter
from contextvoice.types import ContextBundle, as_mono16k

MODEL_SHA = "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03"
MODEL_URL = f"https://openaipublic.azureedge.net/main/whisper/models/{MODEL_SHA}/tiny.en.pt"


def download_model(destination):
    """Use the official Whisper URL and verify its published SHA-256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() == MODEL_SHA:
        return
    partial = destination.with_suffix(".download")
    sha = hashlib.sha256()
    with urllib.request.urlopen(MODEL_URL, timeout=60) as source, partial.open("wb") as output:
        while block := source.read(1024 * 1024):
            output.write(block)
            sha.update(block)
    if sha.hexdigest() != MODEL_SHA:
        raise ValueError("official tiny.en checksum mismatch")
    partial.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=Path("D:/models/tiny.en.pt"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--stage", choices=["tune", "score"])
    parser.add_argument("--split", choices=["dev", "test"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--lead-scheduled", action="store_true")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument(
        "--frozen",
        type=Path,
        default=Path("D:/contextvoice-data/runs/decoder-real/trie-frozen.json"),
    )
    parser.add_argument(
        "--output", type=Path, default=Path("D:/contextvoice-data/runs/decoder-real/trie-dev.json")
    )
    args = parser.parse_args()
    if args.checkpoint.resolve().drive.upper() != "D:":
        parser.error("checkpoint must be on D:")
    for path in (args.output, args.frozen):
        if not path.resolve().is_relative_to(Path("D:/contextvoice-data").resolve()):
            parser.error("outputs must be under D:/contextvoice-data")
    if args.download_only:
        download_model(args.checkpoint)
        print(
            json.dumps(
                {
                    "checkpoint": str(args.checkpoint),
                    "sha256": MODEL_SHA,
                    "bytes": args.checkpoint.stat().st_size,
                }
            )
        )
        return 0
    if not args.manifest or not args.stage or not args.split:
        parser.error("execution requires manifest, stage and split")
    if args.stage == "tune" and args.split != "dev":
        parser.error("strength tuning is dev-only")
    if args.device == "cuda" and not args.lead_scheduled:
        parser.error("CUDA requires explicit lead scheduling")
    if not args.checkpoint.exists():
        parser.error("prefetch checkpoint with --download-only")
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != MODEL_SHA:
        parser.error("checkpoint checksum mismatch")
    import soundfile as sf
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    selected = [r for r in read_jsonl(args.manifest) if r.get("split") == args.split][: args.limit]
    frozen = json.loads(args.frozen.read_text(encoding="utf-8")) if args.stage == "score" else None
    if frozen and args.split == "test" and set(frozen["dev_ids"]) & {r["id"] for r in selected}:
        parser.error("test overlaps tuning IDs")
    strengths = [0.0, 0.5, 1.0, 2.0] if not frozen else sorted({0.0, frozen["strength"]})
    engine = WhisperLogitsAdapter(str(args.checkpoint), device=args.device, strength=0)
    rows, failures = [], []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for label in selected:
            try:
                ctx = load_context(args.manifest.parent, label.get("context_id", ""))
                path = args.manifest.parent / label["audio"]
                audio, rate = sf.read(path, dtype="float32")
                audio = as_mono16k(audio, rate)
                row = {
                    "id": label["id"],
                    "reference": label["text"],
                    "target_terms": label.get("target_terms", []),
                    "context_terms": [t.text for t in ctx.terms],
                    "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
                for strength in strengths:
                    engine.strength = strength
                    result = engine.transcribe(audio, ctx)
                    row[f"strength_{strength}"] = {**asdict(result), "status": "ok"}
                engine.strength = max(strengths)
                result = engine.transcribe(audio, ContextBundle())
                row["no_context_control"] = {**asdict(result), "status": "ok"}
                rows.append(row)
                print(json.dumps({"id": label["id"], "strengths": strengths}), flush=True)
                args.output.write_text(
                    json.dumps({"rows": rows, "failures": failures}, indent=2), encoding="utf-8"
                )
            except Exception as exc:  # noqa: BLE001 -- retain safe failure categories.
                failures.append({"id": label["id"], "error": type(exc).__name__})
    finally:
        engine.close()
    if not rows:
        parser.error(f"no successful rows; failure categories: {failures}")
    if not frozen:

        def objective(strength):
            result = summarize(rows, f"strength_{strength}")
            return (
                result["term_hits"] - 2 * result["term_fa_per_utterance"] * len(rows),
                -result["word_errors"],
            )

        chosen = max(strengths, key=objective)
        frozen = {
            "strength": chosen,
            "tuning_split": "dev",
            "dev_ids": [r["id"] for r in rows],
            "checkpoint_sha256": MODEL_SHA,
            "beam_size": 5,
            "objective": "term_hits - 2*false_terms, then fewer word errors, then weaker bias",
        }
        args.frozen.parent.mkdir(parents=True, exist_ok=True)
        args.frozen.write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    report = {
        "backend": "PyTorch OpenAI Whisper tiny.en, beam_size=5; same checkpoint for all strengths",
        "ct2_comparison": "CT2 results are a separate backend; its scores are not comparable",
        "device": args.device,
        "cpu_threads": 2,
        "manifest": str(args.manifest),
        "split": args.split,
        "selection": "first N split-filtered records",
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": MODEL_SHA,
        "frozen": frozen,
        "attempted": len(selected),
        "succeeded": len(rows),
        "summary": {f"strength_{s}": summarize(rows, f"strength_{s}") for s in strengths},
        "no_context_control": summarize(rows, "no_context_control"),
        "rows": rows,
        "failures": failures,
        "paid_spend_usd": 0,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps({"summary": report["summary"], "frozen": frozen, "failures": failures}, indent=2)
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
