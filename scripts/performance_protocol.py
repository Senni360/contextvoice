"""Freeze duration/ID-only DEV clips and summarize paired app measurements."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

OUTPUT = Path(os.environ.get("CONTEXTVOICE_PERFORMANCE_OUTPUT", "D:/runs/performance-release"))
AUTHORIZATION = OUTPUT / "gpu-authorized.json"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def output_path(path):
    path = Path(path).resolve()
    if not path.is_relative_to(OUTPUT.resolve()):
        raise ValueError("Performance outputs must remain under D:/runs/performance-release")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def require_gpu_authorization(device):
    if device != "cpu" and not AUTHORIZATION.is_file():
        raise PermissionError("GPU batch pending lead authorization file")


def select_clips(rows, duration, count=12, lower=4.5, upper=5.5):
    """Round robin speakers; each speaker's rank uses duration distance then ID only."""
    if count < 2 or not 0 < lower <= 5 <= upper:
        raise ValueError("Require at least two clips and a duration interval containing 5s")
    pools = defaultdict(list)
    for row in rows:
        if row["split"] != "dev":
            continue
        seconds = duration(row)
        if lower <= seconds <= upper:
            pools[row["speaker"]].append((abs(seconds - 5), row["id"], seconds, row))
    for pool in pools.values():
        pool.sort(key=lambda entry: entry[:2])
    selected = []
    while len(selected) < count and any(pools.values()):
        for speaker in sorted(pools):
            if pools[speaker] and len(selected) < count:
                _, _, seconds, row = pools[speaker].pop(0)
                selected.append({**row, "duration_seconds": seconds})
    if len(selected) != count or len({row["speaker"] for row in selected}) < 2:
        raise ValueError("Insufficient eligible DEV clips / multiple voices")
    return selected


def freeze(manifest, destination, count=12):
    import soundfile as sf

    manifest = Path(manifest).resolve()
    destination = output_path(destination)
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]

    def audio_path(row):
        path = (manifest.parent / row["audio"]).resolve()
        if not path.is_relative_to(manifest.parent):
            raise ValueError("Audio escapes dataset")
        return path

    def duration(row):
        info = sf.info(audio_path(row))
        return info.frames / info.samplerate

    clips = select_clips(rows, duration, count)
    for row in clips:
        row["audio_path"] = str(audio_path(row))
        row["audio_sha256"] = sha256(row["audio_path"])
    payload = {
        "schema_version": 1,
        "selection": "DEV only, 4.5-5.5s, sorted-speaker round robin, abs(duration-5) then ID",
        "quality_used_for_selection": False,
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "clips": clips,
    }
    # Refuse accidental replacement after quality has been observed.
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
    return payload


def load_selection(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if sha256(payload["manifest"]) != payload["manifest_sha256"]:
        raise ValueError("Frozen manifest changed")
    for row in payload["clips"]:
        if row["split"] != "dev" or sha256(row["audio_path"]) != row["audio_sha256"]:
            raise ValueError("Frozen DEV audio changed")
    return payload


def percentile(values, quantile):
    """Linear interpolation, matching numpy's default; small-N p95 is descriptive."""
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * quantile
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[(row["phase"], row["context_mode"])].append(row)
    summary = {}
    for (phase, mode), rows in groups.items():
        targets = sum(row["quality"]["target_count"] for row in rows)
        words = sum(row["quality"]["reference_words"] for row in rows)
        summary[f"{phase}/{mode}"] = {
            "requests": len(rows),
            "unique_clips": len({row["id"] for row in rows}),
            "voices": len({row["speaker"] for row in rows}),
            "wall_p50_ms": percentile([row["wall_ms"] for row in rows], 0.5),
            "wall_p95_ms": percentile([row["wall_ms"] for row in rows], 0.95),
            "context_preparation_p50_ms": percentile(
                [
                    row["context_preparation_ms"]
                    for row in rows
                    if row.get("context_preparation_ms") is not None
                ],
                0.5,
            ),
            "context_preparation_p95_ms": percentile(
                [
                    row["context_preparation_ms"]
                    for row in rows
                    if row.get("context_preparation_ms") is not None
                ],
                0.95,
            ),
            "including_preparation_p95_ms": percentile(
                [row["wall_ms"] + (row.get("context_preparation_ms") or 0) for row in rows], 0.95
            ),
            "wall_rtf_p50": percentile(
                [
                    row["wall_ms"] / (row["duration_seconds"] * 1000)
                    for row in rows
                    if row.get("duration_seconds")
                ],
                0.5,
            ),
            "under_1500ms": sum(row["wall_ms"] < 1500 for row in rows),
            "target_hits": sum(row["quality"]["target_hits"] for row in rows),
            "target_count": targets,
            "term_acc": sum(row["quality"]["target_hits"] for row in rows) / targets
            if targets
            else None,
            "term_fa_per_request": sum(row["quality"]["term_fa"] for row in rows) / len(rows),
            "wer": sum(row["quality"]["word_errors"] for row in rows) / max(1, words),
            "stages": {
                stage: {
                    "p50_ms": percentile(
                        [row["timings_ms"][stage] for row in rows if stage in row["timings_ms"]],
                        0.5,
                    ),
                    "p95_ms": percentile(
                        [row["timings_ms"][stage] for row in rows if stage in row["timings_ms"]],
                        0.95,
                    ),
                }
                for stage in sorted({stage for row in rows for stage in row["timings_ms"]})
            },
        }
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("D:/contextvoice-data/datasets/synth-coding-production/manifest.jsonl"),
    )
    parser.add_argument("--output", type=Path, default=OUTPUT / "dev-selection.json")
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    result = freeze(args.manifest, args.output, args.count)
    print(json.dumps({"clips": len(result["clips"]), "selection": str(args.output)}))
