"""Offline paired-corpus validation and cache audit. No model or network imports."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_DATASET = Path("D:/contextvoice-data/datasets/coding-controls")
DEFAULT_OUTPUT = Path("D:/runs/noise-ablation")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def unique(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        if row["id"] in result:
            raise ValueError(f"duplicate id: {row['id']}")
        result[row["id"]] = row
    return result


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def d_output(path: Path) -> Path:
    path = path.resolve()
    if path.drive.casefold() != "d:":
        raise ValueError("large outputs must be on D:")
    return path


def load_dataset(root: Path, *, verify_audio: bool = True):
    manifest = unique(jsonl(root / "manifest.jsonl"))
    metadata = unique(jsonl(root / "metadata.jsonl"))
    if manifest.keys() != metadata.keys():
        raise ValueError("manifest/metadata IDs differ")
    groups = defaultdict(dict)
    families = defaultdict(set)
    for uid, row in manifest.items():
        meta = metadata[uid]
        for field in ("split", "speaker", "text", "target_terms"):
            if meta[field] != row[field]:
                raise ValueError(f"{uid}: manifest/metadata {field} mismatch")
        condition = meta["condition"]
        if condition not in ("clean", "noise") or condition in groups[meta["group_id"]]:
            raise ValueError(f"{uid}: invalid or duplicate pair condition")
        if condition == "clean" and meta["noise_snr_db"] is not None:
            raise ValueError(f"{uid}: clean SNR must be null")
        if condition == "noise" and not isinstance(meta["noise_snr_db"], (float, int)):
            raise ValueError(f"{uid}: noisy SNR missing")
        audio = (root / row["audio"]).resolve()
        if not audio.is_relative_to(root.resolve()):
            raise ValueError("audio leaves dataset")
        if verify_audio and sha256(audio) != meta["audio_sha256"]:
            raise ValueError(f"{uid}: waveform hash mismatch")
        groups[meta["group_id"]][condition] = uid
        families[meta["family"]].add(row["split"])
    for gid, pair in groups.items():
        if set(pair) != {"clean", "noise"}:
            raise ValueError(f"{gid}: missing clean/noise sibling")
        clean, noisy = (metadata[pair[c]] for c in ("clean", "noise"))
        for field in (
            "text",
            "spoken",
            "target_terms",
            "split",
            "speaker",
            "voice",
            "family",
            "category",
            "speed",
            "duration_s",
        ):
            if clean[field] != noisy[field]:
                raise ValueError(f"{gid}: pair {field} differs")
        if manifest[pair["clean"]]["source"] != manifest[pair["noise"]]["source"]:
            raise ValueError(f"{gid}: source differs")
    if any(len(splits) != 1 for splits in families.values()):
        raise ValueError("family leaked across splits")
    return manifest, metadata, dict(groups)


def load_asr(path: Path, *, source_variant: str = "plain") -> tuple[dict, dict]:
    """Normalize real retry JSON, baseline JSONL or text-only controls outputs.

    Only transcript fields enter replay. References/metrics in producer artifacts
    are deliberately discarded. Missing producer waveform hashes stay explicit.
    """
    raw = path.read_bytes()
    provenance = {"path": str(path.resolve()), "sha256": hashlib.sha256(raw).hexdigest()}
    if path.suffix == ".json":
        artifact = json.loads(raw)
        provenance.update(
            {
                k: artifact.get(k)
                for k in (
                    "manifest",
                    "engine",
                    "device",
                    "effective_device",
                    "versions",
                    "backend_diagnostics",
                )
            }
        )
        provenance["producer_cohort_size"] = len(artifact.get("cohort", []))
        provenance["producer_model_weight_hash"] = artifact.get("model_sha256")
        source_key = {"plain": "no_context", "hints": "hints"}[source_variant]
        rows = []
        for row in artifact["records"]:
            branch = row.get(source_key, {})
            rows.append(
                {
                    "id": row["id"],
                    "transcript": branch.get("transcript"),
                    "status": "ok" if branch.get("transcript") else "error",
                    "error": branch.get("error"),
                    "audio_sha256": row.get("audio_sha256"),
                }
            )
    else:
        rows = []
        for row in jsonl(path):
            variant = row.get("variant", row.get("ablation", "plain"))
            if variant == "none" and source_variant == "plain":
                variant = "plain"
            if variant != source_variant:
                continue
            transcript = row.get("base_transcript", row.get("transcript"))
            if transcript is None and isinstance(row.get("hypothesis"), str):
                transcript = {"text": row["hypothesis"], "words": [], "engine": "cached-text-only"}
            rows.append(
                {
                    "id": row["id"],
                    "transcript": transcript,
                    "status": row.get("status", "ok"),
                    "error": row.get("error"),
                    "audio_sha256": row.get("audio_sha256"),
                }
            )
    return unique(rows), provenance


def load_phones(path: Path, metadata: dict) -> dict:
    result = unique(jsonl(path))
    for uid, row in result.items():
        if uid not in metadata or row.get("audio_sha256") != metadata[uid]["audio_sha256"]:
            raise ValueError(f"{uid}: phone/audio hash mismatch")
        if not all(row.get(k) for k in ("model_id", "model_revision", "model_sha256")):
            raise ValueError(f"{uid}: missing acoustic model provenance")
        if not isinstance(row.get("phones"), dict) or not row["phones"].get("engine"):
            raise ValueError(f"{uid}: not a recognized acoustic phone sequence")
    identities = defaultdict(list)
    for uid, row in result.items():
        identities[metadata[uid]["group_id"]].append(
            {
                k: row.get(k)
                for k in ("model_id", "model_revision", "model_sha256", "device", "config")
            }
        )
    if any(any(value != values[0] for value in values[1:]) for values in identities.values()):
        raise ValueError("paired phone recognizer configurations differ")
    return result


def audit(root: Path, asr_paths: list[Path], phone_path: Path | None) -> dict:
    manifest, metadata, groups = load_dataset(root)
    phones = load_phones(phone_path, metadata) if phone_path else {}
    sources = []
    for path in asr_paths:
        records, provenance = load_asr(path)
        unknown = set(records) - set(manifest)
        if unknown:
            raise ValueError(f"unknown cached ASR IDs: {sorted(unknown)[:3]}")
        valid = set()
        for uid, row in records.items():
            if row["audio_sha256"] and row["audio_sha256"] != metadata[uid]["audio_sha256"]:
                raise ValueError(f"{uid}: ASR/audio hash mismatch")
            if row["status"] == "ok" and row["transcript"] is not None:
                valid.add(uid)
        sources.append(
            {
                **provenance,
                "rows": len(records),
                "successes": len(valid),
                "producer_audio_hash_missing": sum(not r["audio_sha256"] for r in records.values()),
                "matched_asr_pairs": sum(set(pair.values()) <= valid for pair in groups.values()),
                "matched_asr_phone_pairs": sum(
                    set(pair.values()) <= valid & phones.keys() for pair in groups.values()
                ),
            }
        )
    return {
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": str(root.resolve()),
        "manifest_sha256": sha256(root / "manifest.jsonl"),
        "metadata_sha256": sha256(root / "metadata.jsonl"),
        "clips": len(manifest),
        "pairs": len(groups),
        "splits": dict(Counter(r["split"] for r in manifest.values())),
        "sources": dict(Counter(r["source"] for r in manifest.values())),
        "voices": dict(Counter(r["voice"] for r in metadata.values())),
        "snr_db": dict(Counter(str(r["noise_snr_db"]) for r in metadata.values())),
        "phone_rows": len(phones),
        "phone_pairs": sum(set(p.values()) <= phones.keys() for p in groups.values()),
        "asr_caches": sources,
        "gpu_authorized": (DEFAULT_OUTPUT / "gpu-authorized.json").exists(),
        "paid_calls": 0,
        "new_inference": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--asr", type=Path, action="append", default=[])
    parser.add_argument("--phones", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "cache-audit.json")
    args = parser.parse_args()
    result = audit(args.dataset, args.asr, args.phones)
    write_json(d_output(args.output), result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("clips", "pairs", "phone_rows", "phone_pairs", "gpu_authorized")
            }
        )
    )


if __name__ == "__main__":
    main()
