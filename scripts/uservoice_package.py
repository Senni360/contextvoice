"""Audit and freeze a local-only synthetic voice package without exposing text."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import wave
from array import array
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath


DEFAULT_ROOT = Path("D:/contextvoice-data/sprint3-groups/B/uservoice_v1")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def local_audio(root: Path, value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("missing_audio_path")
    relative = Path(value.replace("\\", "/"))
    windows = PureWindowsPath(value)
    if relative.is_absolute() or windows.drive or ".." in relative.parts:
        raise ValueError("audio_path_must_be_relative_and_contained")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("audio_missing_or_outside_package")
    return path


def canonical(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.casefold()))


def footprint(root: Path) -> int:
    resolved = root.resolve()
    size = 0
    for path in root.rglob("*"):
        if not path.resolve().is_relative_to(resolved):
            raise ValueError("budget_root_contains_external_link")
        if path.is_file():
            size += path.stat().st_size
    return size


def audit(root: Path, *, budget_root: Path | None = None, max_gb: float = 30,
          hash_audio: bool = False) -> dict:
    """Validate every row; return aggregate information and integrity hashes only.

    Intended synthesis text remains a synthetic label until independent listening.
    ASR agreement is useful QA and cannot upgrade a label to user-gold.
    """
    if not math.isfinite(max_gb) or max_gb <= 0:
        raise ValueError("max_gb_must_be_positive")
    root = root.resolve()
    manifest = root / "manifest.jsonl"
    manifest_hash = digest(manifest)
    counters = {key: Counter() for key in ("split", "source", "language", "condition",
                                           "label_provenance", "audio_qa")}
    identifiers, families, sources, texts, audios = set(), {}, {}, {}, set()
    hashes, rates = {}, Counter()
    samples = target_count = trap_count = audio_bytes = 0
    duration = 0.0
    quality = Counter()
    with manifest.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"row_{line_number}_must_be_object")
            identifier = row.get("id")
            if not isinstance(identifier, str) or not identifier or identifier in identifiers:
                raise ValueError(f"row_{line_number}_invalid_or_duplicate_id")
            identifiers.add(identifier)
            text, spoken = row.get("text"), row.get("spoken", row.get("text"))
            if not isinstance(text, str) or not text.strip() or not isinstance(spoken, str) or not spoken.strip():
                raise ValueError(f"row_{line_number}_missing_text")
            split = row.get("split")
            if split not in {"train", "dev", "test"}:
                raise ValueError(f"row_{line_number}_invalid_split")
            family = row.get("family_id", row.get("source_id"))
            if not isinstance(family, str) or not family:
                raise ValueError(f"row_{line_number}_missing_family_id")
            if family in families and families[family] != split:
                raise ValueError("source_family_crosses_splits")
            families[family] = split
            source_id = row.get("source_id")
            if source_id:
                if source_id in sources and sources[source_id] != split:
                    raise ValueError("source_id_crosses_splits")
                sources[source_id] = split
            for value in (text, spoken):
                key = canonical(value)
                if key in texts and texts[key] != split:
                    raise ValueError("equivalent_text_crosses_splits")
                texts[key] = split
            provenance = row.get("label_provenance")
            if not provenance:
                raise ValueError(f"row_{line_number}_missing_label_provenance")
            kind = provenance.get("kind", "") if isinstance(provenance, dict) else provenance
            if "gold" in str(kind).casefold() and not row.get("user_review_id"):
                raise ValueError("gold_requires_explicit_user_review_id")
            targets, traps = row.get("target_terms", []), row.get("trap_terms", [])
            for terms in (targets, traps):
                if not isinstance(terms, list) or not all(isinstance(t, str) and t.strip() for t in terms):
                    raise ValueError(f"row_{line_number}_invalid_terms")
            for term in targets:
                if not re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text):
                    raise ValueError(f"row_{line_number}_target_absent_from_text")
            for term in traps:
                if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text):
                    raise ValueError(f"row_{line_number}_trap_present_in_text")
            path = local_audio(root, row.get("audio"))
            if path in audios:
                raise ValueError("duplicate_audio_path")
            audios.add(path)
            with wave.open(str(path), "rb") as audio:
                rate, frames = audio.getframerate(), audio.getnframes()
                if rate <= 0 or frames <= 0 or audio.getnchannels() != 1 or audio.getsampwidth() != 2:
                    raise ValueError("audio_requires_nonempty_mono_pcm16")
                if audio.getcomptype() != "NONE":
                    raise ValueError("compressed_wav_not_supported")
                # Reading the declared frames detects truncated synthesis output.
                pcm = audio.readframes(frames)
                if len(pcm) != frames * 2:
                    raise ValueError("truncated_audio")
                values = array("h", pcm)
                if not any(values):
                    raise ValueError("silent_audio_requires_synthesis_retry")
                if any(abs(value) >= 32760 for value in values):
                    quality["clips_with_full_scale_samples"] += 1
            duration += frames / rate
            audio_bytes += path.stat().st_size
            rates[str(rate)] += 1
            samples += 1
            target_count += len(set(targets))
            trap_count += len(set(traps))
            for key, counter in counters.items():
                value = row.get(key, "unverified" if key == "audio_qa" else "unknown")
                if isinstance(value, dict):
                    value = value.get("name", value.get("status", "structured"))
                counter[str(value)] += 1
            if hash_audio:
                hashes[path.relative_to(root).as_posix()] = digest(path)
    if not samples:
        raise ValueError("empty_package")
    if digest(manifest) != manifest_hash:
        raise ValueError("manifest_changed_during_audit_retry_after_generation")
    budget_root = (budget_root or root.parent).resolve()
    if not root.is_relative_to(budget_root):
        raise ValueError("package_must_be_inside_budget_root")
    total_bytes = footprint(budget_root)
    if total_bytes >= max_gb * 1_000_000_000:
        raise ValueError("group_storage_budget_exceeded")
    return {
        "version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "local_user_voice_eval_and_training_only",
        "privacy": "private_audio_text_and_embeddings_do_not_upload_or_commit",
        "label_limit": "intended_synthetic_text_not_user_gold_or_listening_verified",
        "manifest_sha256": manifest_hash, "samples": samples,
        "families": len(families), "distinct_written_or_spoken_texts": len(texts),
        "target_terms": target_count, "trap_terms": trap_count,
        "audio_seconds": round(duration, 3), "audio_bytes": audio_bytes,
        "group_storage_bytes": total_bytes, "storage_limit_bytes": int(max_gb * 1_000_000_000),
        "sample_rates": dict(rates), **{key: dict(value) for key, value in counters.items()},
        "signal_quality": dict(quality),
        "audio_sha256": hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--budget-root", type=Path)
    parser.add_argument("--max-gb", type=float, default=30)
    parser.add_argument("--hash-audio", action="store_true")
    args = parser.parse_args()
    report = audit(args.root, budget_root=args.budget_root, max_gb=args.max_gb,
                   hash_audio=args.hash_audio)
    output = args.root / "package.json"
    partial = output.with_suffix(".json.part")
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    partial.replace(output)
    print(json.dumps({key: value for key, value in report.items() if key != "audio_sha256"}))


if __name__ == "__main__":
    main()
