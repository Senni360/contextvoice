"""Select private, whole-clip Handy references and date-disjoint heldouts on CPU.

Never emits transcripts to stdout. Text is app silver, NOT listened or user gold.
All generated artifacts must live under the Group B data directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

B_ROOT = Path("D:/contextvoice-data/sprint3-groups/B")
ENGLISH = set("the a an is are this that it you i we to of and for with can could should please what how do does have need want in on my your so but not make use will would let's".split())
DUTCH = set("de het een ik jij je wij we dat dit niet wel van naar voor met zijn worden heb heeft kan moet graag kun dus ook als om deze die".split())
TECHNICAL = re.compile(r"\b(?:api|asr|llm|tts|gpu|cpu|cuda|python|typescript|javascript|react|git|github|branch|worktree|commit|code|coding|model|models|token|tokens|embedding|embeddings|whisper|gemma|gemini|claude|codex|openrouter|context|contextvoice|prompt|prompts|server|database|sqlite|function|functions|test|tests|script|scripts|agent|agents|repo|repository|backend|frontend|benchmark)\b", re.I)


def private_path(path: Path, root: Path = B_ROOT) -> Path:
    """Reject accidental private output outside the assigned storage root."""
    path = path.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Private output must stay inside Group B storage")
    return path


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def text_language(text: str) -> dict:
    words = re.findall(r"[a-z]+", text.lower())
    en = sum(w in ENGLISH and w not in DUTCH for w in words)
    nl = sum(w in DUTCH and w not in ENGLISH for w in words)
    likely = "en" if en >= 4 and en >= 3 * max(1, nl) else "uncertain_or_nl"
    return {"language": likely, "language_method": "app_text_stopwords_heuristic",
            "language_verified_by_listening": False, "english_markers": en,
            "dutch_markers": nl}


def audio_quality(audio: np.ndarray, sample_rate: int) -> dict:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if not len(audio) or not np.isfinite(audio).all():
        return {"acceptable": False, "reason": "empty_or_nonfinite"}
    peak = float(np.max(np.abs(audio)))
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
    frame = max(1, sample_rate // 50)
    frames = audio[:len(audio) // frame * frame].reshape(-1, frame)
    energies = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    active = float(np.mean(energies > max(0.008, rms * 0.25)))
    clipped = float(np.mean(np.abs(audio) >= 0.999))
    return {"acceptable": peak > 0.03 and rms > 0.012 and active >= 0.45 and clipped < 0.001,
            "peak": peak, "rms": rms, "active_frame_fraction": active,
            "clipped_sample_fraction": clipped, "duration_s": len(audio) / sample_rate,
            "sample_rate": sample_rate, "method": "CPU waveform screening, no listening or noise/source separation"}


def load_candidates(source: Path) -> list[dict]:
    uri = (source / "history.db").resolve().as_uri() + "?mode=ro&immutable=1"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT id,file_name,timestamp,transcription_text,post_processed_text FROM transcription_history ORDER BY timestamp,id").fetchall()
    candidates = []
    for row in rows:
        audio = (source / "recordings" / row["file_name"]).resolve()
        if not audio.is_relative_to((source / "recordings").resolve()) or not audio.is_file():
            continue
        info = sf.info(audio)
        if not 6 <= info.duration <= 15:
            continue
        language = text_language(row["transcription_text"])
        if language["language"] != "en":
            continue
        signal, rate = sf.read(audio, dtype="float32", always_2d=False)
        quality = audio_quality(signal, rate)
        if not quality["acceptable"]:
            continue
        terms = sorted(set(TECHNICAL.findall(row["transcription_text"])), key=str.lower)
        candidates.append({"id": f"handy-{row['id']}", "source_id": row["id"],
                           "source_audio": str(audio), "timestamp": row["timestamp"],
                           "date": datetime.fromtimestamp(row["timestamp"], timezone.utc).date().isoformat(),
                           "text": row["transcription_text"], "app_raw": row["transcription_text"],
                           "app_post": row["post_processed_text"],
                           "text_provenance": "Handy transcription_text; app silver, not listened or user gold",
                           "segment_start_s": 0.0, "segment_end_s": info.duration,
                           "duration_s": info.duration, "quality": quality, **language,
                           "target_terms": terms, "target_terms_provenance": "regex candidates in app raw; NOT verified targets",
                           "category": "technical" if terms else "negative_candidate"})
    return candidates


def select(candidates: list[dict], n_refs: int = 5, n_heldout: int = 24,
           cutoff: str = "2026-09-01", heldout_start: str = "2026-09-09") -> tuple[list, list]:
    refs_pool = [c for c in candidates if c["date"] < cutoff]
    test_pool = [c for c in candidates if c["date"] >= heldout_start]
    rank = lambda c: (-c["quality"]["active_frame_fraction"], c["quality"]["clipped_sample_fraction"], c["id"])
    refs = sorted(refs_pool, key=rank)[:n_refs]
    technical = sorted([c for c in test_pool if c["category"] == "technical"], key=rank)
    negative = sorted([c for c in test_pool if c["category"] != "technical"], key=rank)
    negatives_wanted = min(len(negative), max(5, n_heldout // 3))
    heldout = negative[:negatives_wanted] + technical[:n_heldout - negatives_wanted]
    chosen = {c["id"] for c in heldout}
    heldout += [c for c in sorted(test_pool, key=rank) if c["id"] not in chosen][:n_heldout - len(heldout)]
    if len(refs) < n_refs or len(heldout) < n_heldout:
        raise ValueError("Insufficient clean date-disjoint clips; do not silently relax protocol")
    return refs, sorted(heldout, key=lambda c: (c["timestamp"], c["id"]))


def build(source: Path, output: Path, n_refs: int = 5, n_heldout: int = 24) -> dict:
    output = private_path(output)
    if (output / "references.json").exists() or (output / "heldout.jsonl").exists():
        raise FileExistsError("Frozen manifests already exist; use a new output directory")
    candidates = load_candidates(source)
    refs, heldout = select(candidates, n_refs, n_heldout)
    for split, items in (("reference", refs), ("heldout", heldout)):
        for item in items:
            destination = output / "audio" / f"{item['id']}.wav"
            destination.parent.mkdir(parents=True, exist_ok=True)
            signal, rate = sf.read(item["source_audio"], dtype="float32", always_2d=False)
            if signal.ndim > 1:
                signal = signal.mean(axis=1)
            sf.write(destination, signal, rate, subtype="PCM_16")
            item.update(audio=str(destination), split=split,
                        source_sha256=hashlib.sha256(Path(item["source_audio"]).read_bytes()).hexdigest())
    summary = {"candidate_count": len(candidates), "references": len(refs), "heldout": len(heldout),
               "heldout_technical": sum(c["category"] == "technical" for c in heldout),
               "heldout_negative_candidates": sum(c["category"] != "technical" for c in heldout),
               "date_disjoint": True, "reference_dates": sorted({c["date"] for c in refs}),
               "heldout_dates": sorted({c["date"] for c in heldout})}
    atomic_json(output / "references.json", {"schema_version": 1, "provenance": "Whole short clips from read-only immutable copied Handy DB. Text and language provisional app silver. No listened text.", "summary": summary, "references": refs})
    manifest = output / "heldout.jsonl"
    temporary = manifest.with_suffix(".jsonl.tmp")
    temporary.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in heldout), encoding="utf-8")
    temporary.replace(manifest)
    atomic_json(output / "selection_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("D:/contextvoice-data/user-dictation/handy"))
    parser.add_argument("--output", type=Path, default=B_ROOT / "references")
    parser.add_argument("--references", type=int, default=5)
    parser.add_argument("--heldout", type=int, default=24)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.output, args.references, args.heldout)))


if __name__ == "__main__":
    main()
