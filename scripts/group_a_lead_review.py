"""Stdlib-only Group A artifact and held-out exclusion checks; no transcript output."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path("D:/contextvoice-data/sprint3-groups/A")
CORPUS = Path("D:/contextvoice-data/datasets/user-dictation-s3")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def review():
    source = rows(CORPUS / "manifest.jsonl")
    excluded_ids = {r["id"] for r in source if r["split"] == "test"}
    for path in [Path("D:/contextvoice-data/user-review/pack.json")]:
        if path.exists():
            excluded_ids.update(r["id"] for r in read(path).get("clips", []))
    excluded_hashes = {r["audio_sha256"] for r in source if r["id"] in excluded_ids}
    report = {"reviewed_at": datetime.now(UTC).isoformat(), "cpu_only": True,
              "split_counts": dict(Counter(r["split"] for r in source)), "tracks": {}}
    for track in ["trie", "eval", "adapt", "parakeet"]:
        root = ROOT / track
        artifacts = []
        for filename in ["protocol.json", "freeze.json", "status.json", "dev.jsonl",
                         "test.jsonl", "batches.jsonl", "dev-summary.json", "test-summary.json"]:
            path = root / filename
            if path.is_file():
                artifacts.append({"name": filename, "bytes": path.stat().st_size, "sha256": sha(path)})
        value = {"artifacts": artifacts}
        if (root / "batches.jsonl").exists():
            batches = rows(root / "batches.jsonl")
            holds = [r["hold_seconds"] for r in batches if isinstance(r.get("hold_seconds"), (int, float))]
            value.update(recorded_gpu_chunks=len(holds), max_gpu_hold_seconds=max(holds, default=None),
                         over_ten_minutes=sum(t > 600 for t in holds))
        if track == "adapt" and (root / "items.jsonl").exists():
            items = rows(root / "items.jsonl")
            fit = [r for r in items if r["role"] in {"train", "validation"}]
            train = [r for r in items if r["role"] == "train"]
            other = [r for r in items if r["role"] != "train"]
            value.update(role_counts=dict(Counter(r["role"] for r in items)),
                         independently_labeled_clips=sum(bool(r.get("label_independent")) for r in items),
                         main_test_or_current_review_fit_overlap=sum(r["id"] in excluded_ids for r in fit),
                         excluded_audio_fit_overlap=sum(r["audio_sha256"] in excluded_hashes for r in fit),
                         train_later_dates_overlap=len({r["date"] for r in train} & {r["date"] for r in other}),
                         train_heldout_audio_overlap=len({r["audio_sha256"] for r in train} & {r["audio_sha256"] for r in other}))
        if track == "trie" and (root / "protocol.json").exists():
            protocol = read(root / "protocol.json")
            dev = protocol.get("dev", [])
            value.update(dev_cases=len(dev), test_cases=len(protocol.get("test", [])),
                         main_test_or_current_review_dev_overlap=sum(r["id"] in excluded_ids for r in dev),
                         dev_test_id_overlap=len({r["id"] for r in dev} & {r["id"] for r in protocol.get("test", [])}))
        report["tracks"][track] = value
    target = ROOT / "lead-artifact-review.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    return report


if __name__ == "__main__":
    try:
        print(json.dumps(review()))
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        raise SystemExit(1) from None
