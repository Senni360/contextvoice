"""Freeze date splits and private label provenance without exposing text."""

from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path

ROOT = Path("D:/contextvoice-data/sprint3-groups/A/adapt")
CORPUS = Path("D:/contextvoice-data/datasets/user-dictation-s3")
PRIORITY = Path("D:/contextvoice-data/sprint3-coordination/gpu-priority.md")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def review_exclusions(paths):
    ids, hashes = set(), set()
    for path in paths:
        if not Path(path).exists():
            continue
        obj = read_json(path)
        for clip in obj.get("clips", []):
            ids.add(clip["id"])
            meta = clip.get("metadata", {})
            if meta.get("audio_sha256"):
                hashes.add(meta["audio_sha256"])
    return ids, hashes


def split_rows(source, excluded_ids, excluded_hashes):
    """Later dev dates validate; all main-test audio hashes are excluded from fit."""
    test_hashes = {r["audio_sha256"] for r in source if r["split"] == "test"}
    banned_hashes = test_hashes | excluded_hashes | {
        r["audio_sha256"] for r in source if r["id"] in excluded_ids
    }
    dates = sorted({r["date"] for r in source if r["split"] == "dev"})
    validation_dates = set(dates[-max(1, len(dates) // 5):])
    validation_hashes = {r["audio_sha256"] for r in source if r["split"] == "dev" and r["date"] in validation_dates}
    out = {"train": [], "validation": [], "test": []}
    for row in source:
        if row["source"] != "handy" or row["duration_s"] > 30 or not row["transcription_text"]:
            continue
        if row["split"] == "test":
            out["test"].append(row)
        elif row["id"] not in excluded_ids and row["audio_sha256"] not in banned_hashes:
            key = "validation" if row["date"] in validation_dates else "train"
            if key == "train" and row["audio_sha256"] in validation_hashes:
                continue
            out[key].append(row)
    for key in out:
        out[key].sort(key=lambda r: (r["date"], r["id"]))
    return out


def prepare():
    if (ROOT / "freeze.json").exists():
        raise FileExistsError("immutable freeze already exists")
    source = rows(CORPUS / "manifest.jsonl")
    packs = sorted(Path("D:/contextvoice-data/user-review").glob("**/pack.json"))
    # Include rebuilt packs saved outside the current review directory.
    packs += sorted(Path("D:/contextvoice-data/runs").glob("**/*pack.json"))
    ids, hashes = review_exclusions(packs)
    splits = split_rows(source, ids, hashes)
    silver_path = Path("D:/contextvoice-data/runs/s3-u-eval/silver.jsonl")
    silver = {r["id"]: r for r in rows(silver_path) if r.get("label_tier") == "silver" and r.get("text")}
    frozen = []
    for role, subset in splits.items():
        for row in subset:
            label = silver.get(row["id"])
            independent = bool(label)
            text = label["text"] if label else row.get("post_processed_text") or row["transcription_text"]
            provenance = label["provenance"] if label else {
                "source": "Handy app post_processed_text" if row.get("post_processed_text") else "Handy raw transcription_text",
                "circular": True, "gold": False, "t3_sent_used": False,
                "postprocessor_identity": "reported Haiku app rewrite; not independently authenticated",
            }
            frozen.append({**row, "role": role, "label": text, "label_independent": independent,
                           "adapt_label_provenance": provenance,
                           "target_terms": label.get("target_terms", []) if label else [],
                           "audio_path": str(CORPUS / row["audio"])})
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "items.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in frozen), encoding="utf-8")
    freeze = {
        "manifest_sha256": digest(CORPUS / "manifest.jsonl"), "silver_sha256": digest(silver_path),
        "items_sha256": digest(ROOT / "items.jsonl"), "review_packs": {str(p): digest(p) for p in packs},
        "review_excluded_ids": sorted(ids), "main_test_ids": sorted(r["id"] for r in source if r["split"] == "test"),
        "counts": dict(collections.Counter(r["role"] for r in frozen)),
        "independent_labels": dict(collections.Counter(r["role"] for r in frozen if r["label_independent"])),
        "language_counts": {key: dict(collections.Counter(r["language"] for r in frozen if r["role"] == key)) for key in splits},
        "priority_sha256": digest(PRIORITY) if PRIORITY.exists() else None,
        "scope": "<=30-second nonempty Handy recordings; date-held-out; main test and review hashes excluded from fitting",
        "config": {"rank": 8, "alpha": 16, "learning_rate": 0.0001, "accumulation": 2, "seed": 31415,
                   "max_label_tokens": 256, "decoder_query_value_self_cross": True},
    }
    write_json(ROOT / "freeze.json", freeze)
    return {k: freeze[k] for k in ["counts", "independent_labels", "language_counts", "scope"]}


def check_exclusions():
    freeze = read_json(ROOT / "freeze.json")
    packs = sorted(Path("D:/contextvoice-data/user-review").glob("**/pack.json"))
    packs += sorted(Path("D:/contextvoice-data/runs").glob("**/*pack.json"))
    ids, hashes = review_exclusions(packs)
    fit = [r for r in rows(ROOT / "items.jsonl") if r["role"] in {"train", "validation"}]
    if any(r["id"] in ids or r["audio_sha256"] in hashes for r in fit):
        raise ValueError("rebuilt review pack overlaps frozen adaptation data")
    if digest(CORPUS / "manifest.jsonl") != freeze["manifest_sha256"]:
        raise ValueError("main manifest changed")
    if digest(ROOT / "items.jsonl") != freeze["items_sha256"]:
        raise ValueError("adaptation items changed")


def priority_check():
    expected = read_json(ROOT / "freeze.json")["priority_sha256"]
    if PRIORITY.exists() and digest(PRIORITY) != expected:
        raise RuntimeError("priority notice changed: inspect new windows before acknowledging")

