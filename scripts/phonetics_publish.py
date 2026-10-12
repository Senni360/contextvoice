"""Expose actual acoustic outputs as discoverable root-level, reference-free JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from contextvoice.config import RUNS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUNS_DIR / "phonetics-real")
    parser.add_argument("--kind", choices=["pilot", "controls"], default="pilot")
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    run = args.run or args.root / "cpu-onnx"
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary["device"] != "cpu":
        parser.error("this publisher creates CPU readiness only; keep CUDA completion separate")
    records = [
        json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "phones").glob("*.json"))
    ]
    assert len(records) == summary["completed"], "stale/missing files in run directory"
    for record in records:
        assert record["phones"]["engine"] in {"wav2vec2-espeak", "wav2vec2-espeak-onnx-fp32"}
        assert (
            hashlib.sha256(Path(record["audio"]).read_bytes()).hexdigest() == record["audio_sha256"]
        )
    model_file = Path(summary["model_path"]) / (
        "model.fp32.onnx" if summary["backend"] == "onnx" else "pytorch_model.bin"
    )
    with model_file.open("rb") as stream:
        model_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    for record in records:
        record.update(model_file=str(model_file), model_sha256=model_sha256)
        (run / "phones" / (record["id"] + ".json")).write_text(
            json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    source = json.loads((args.root / "download.json").read_text(encoding="utf-8"))
    source_vocab = json.loads(
        (Path(source["snapshot_path"]) / "vocab.json").read_text(encoding="utf-8")
    )
    onnx = json.loads((args.root / "download-onnx.json").read_text(encoding="utf-8"))
    exported = json.loads((Path(onnx["snapshot_path"]) / "vocab.json").read_text(encoding="utf-8"))
    assert {str(i): phone for phone, i in source_vocab.items()} == exported["id_to_phoneme"]
    assert exported["blank_id"] == 0 and exported["sample_rate"] == 16000
    args.root.mkdir(parents=True, exist_ok=True)
    cache = args.root / f"{args.kind}-phones.jsonl"
    cache.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8"
    )
    index = args.root / f"{args.kind}-phones.index.json"
    index.write_text(
        json.dumps({r["id"]: str(run / "phones" / (r["id"] + ".json")) for r in records}, indent=2),
        encoding="utf-8",
    )
    ready = {
        "status": "ready",
        "kind": args.kind,
        "created_at": datetime.now(UTC).isoformat(),
        "evidence": f"REAL WAV files recognized by local {summary['backend']} CPU, not a parity fixture",
        "clips": len(records),
        "cache": str(cache),
        "index": str(index),
        "run": str(run),
        "model_id": summary["model_id"],
        "model_revision": summary["model_revision"],
        "model_file": str(model_file),
        "model_sha256": model_sha256,
        "backend": summary["backend"],
        "device": summary["device"],
        "verified_vocab": True,
        "vocabulary_tokens": len(source_vocab),
        "summary": str(run / "summary.json"),
        "warm_latency_ms": summary["warm_latency_ms"],
        "aggregate_rtf": summary["aggregate_rtf"],
        "diagnostic_per": summary["per"]["per"],
        "gpu_complete": False,
    }
    (args.root / f"{args.kind}-acoustic-cpu-ready.json").write_text(
        json.dumps(ready, indent=2), encoding="utf-8"
    )
    published = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in args.root.glob("*-acoustic-cpu-ready.json")
    ]
    aggregate = {
        "status": "ready",
        "gpu_complete": False,
        "caches": {item["kind"]: item for item in published},
    }
    (args.root / "acoustic-cpu-ready.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8"
    )
    progress = "Actual phonetic audio outputs are ready on CPU. GPU status is separate below.\n\n"
    for item in sorted(published, key=lambda item: item["kind"]):
        progress += (
            f"{item['kind']}: {item['clips']} REAL recognized WAV clips, {item['backend']} / {item['device']}.\n"
            f"Model: {item['model_id']} @ {item['model_revision']}; original 392-token vocabulary verified exactly.\n"
            f"Cache: {item['cache']}\nIndex: {item['index']}\nPer-clip JSON: {item['run']}\\phones\n"
            f"Summary: {item['summary']}\nMedian warm: {item['warm_latency_ms']['median']:.2f} ms; "
            f"aggregate RTF {item['aggregate_rtf']:.3f}; diagnostic eSpeak PER {item['diagnostic_per']:.2%}.\n\n"
        )
    progress += (
        "Every cache row contains id, audio path + encoded-WAV SHA-256, model-file SHA-256/config/revision, "
        "stage_latency_ms, and phones={phones:[{symbol,start,end,prob}],engine,latency_ms}. "
        "Reference IPA/text is stored separately under diagnostics and never used in candidate generation.\n\n"
        "parity-selfcheck.json compares the CPU cache to itself and is ONLY an artifact-reader check. "
        "CPU readiness is separate from gpu-complete.json.\n"
    )
    for name in ("onnx-torch-cpu-parity.json", "onnx-torch-parity.json"):
        path = args.root / name
        if path.exists():
            parity = json.loads(path.read_text(encoding="utf-8"))
            progress += (
                f"Real-audio runtime parity: {path}; {parity['pairs']} matched audio hashes, "
                f"{parity['raw_identical_clips']} identical token streams, "
                f"{parity['token_edits']} edits / {parity['a_phone_units']} phone units.\n"
            )
    progress += (
        f"Status observed at {datetime.now(UTC).isoformat()}: "
        f"shared torch installed={(RUNS_DIR.parent / 'venv/Lib/site-packages/torch/__init__.py').exists()}; "
        f"ASR GPU gate present={(RUNS_DIR / 'asr-gpu/gpu-complete.json').exists()}; "
        f"phonetics GPU complete={(args.root / 'gpu-complete.json').exists()}.\n"
    )
    (args.root / "progress.md").write_text(progress, encoding="utf-8")
    # Also publish at the exact shorthand location named by the lead.
    mirror = Path("D:/runs/phonetics-real")
    mirror.mkdir(parents=True, exist_ok=True)
    (mirror / "progress.md").write_text(progress, encoding="utf-8")
    (mirror / "acoustic-cpu-ready.json").write_text(
        json.dumps(aggregate, indent=2), encoding="utf-8"
    )
    (mirror / cache.name).write_bytes(cache.read_bytes())
    (mirror / index.name).write_bytes(index.read_bytes())
    print(json.dumps(ready, indent=2))


if __name__ == "__main__":
    main()
