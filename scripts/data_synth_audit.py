"""Physical audio, hash, and coverage audit of a completed synthetic dataset."""
from __future__ import annotations

import argparse
import json
import platform
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import soundfile as sf

from contextvoice.data.synth import tagged_spend, validate_dataset
from contextvoice.data.synth_assets import json_write, sha256
from contextvoice.data.synth_freeze import freeze_dataset


def audit(dataset: Path) -> dict:
    report = validate_dataset(dataset)
    rows = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    conditions = Counter()
    targets = Counter()
    per_repo = Counter()
    voice_conditions = defaultdict(Counter)
    text_splits = defaultdict(set)
    durations, rms_values, peaks = [], [], []
    for row in rows:
        path = dataset / row["audio"]
        audio, sr = sf.read(path, dtype="float32")
        rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
        if not np.isfinite(audio).all() or rms < .001:
            raise ValueError(f"Non-finite or silent audio: {row['id']}")
        settings = json.loads((dataset / "recipes" / f"{row['id']}.json").read_text(encoding="utf-8"))
        if sha256(path) != settings["sha256"]:
            raise ValueError(f"WAV checksum mismatch: {row['id']}")
        if abs(len(audio) / sr - settings["duration_s"]) > 1 / sr:
            raise ValueError(f"Duration mismatch: {row['id']}")
        conditions[settings["mode"]] += 1
        voice_conditions[row["speaker"]][settings["mode"]] += 1
        text_splits[row["text"]].add(row["split"])
        targets.update(row["target_terms"])
        per_repo[row["context_id"]] += 1
        durations.append(len(audio) / sr)
        rms_values.append(rms)
        peaks.append(float(np.max(np.abs(audio))))
    packages = {}
    for name in ("numpy", "scipy", "soundfile", "kokoro-onnx", "onnxruntime",
                 "espeakng-loader", "phonemizer", "httpx"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = "not installed"
    if not (dataset / "runtime.json").exists():
        json_write(dataset / "runtime.json", {"python": platform.python_version(),
                                              "platform": platform.platform(), "packages": packages})
    report.update({"conditions": dict(conditions), "per_repo": dict(per_repo),
                   "voice_conditions": {voice: dict(counts) for voice, counts in voice_conditions.items()},
                   "cross_split_duplicate_texts": sum(len(splits) > 1 for splits in text_splits.values()),
                   "target_occurrences": sum(targets.values()), "unique_target_terms": len(targets),
                   "duration_min_s": round(min(durations), 3),
                   "duration_max_s": round(max(durations), 3),
                   "minimum_rms": round(min(rms_values), 6), "maximum_peak": round(max(peaks), 6),
                   "audio_bytes": sum((dataset / row["audio"]).stat().st_size for row in rows),
                   "tag_spend_usd": tagged_spend(), "verified_audio_hashes": len(rows)})
    json_write(dataset / "audit.json", report)
    freeze_dataset(dataset)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.dataset), indent=2))
