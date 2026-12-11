"""Offline invariants for the public-talk importer (fixture audio is artificial)."""

import gzip
import io
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from contextvoice.data import talk_pool as pool


def annotation(text="Nvidia developed CUDA.", *, start=10, end=16, speaker="42", talk="speech"):
    return {
        "id_": str(start),
        "paragraph_id": talk,
        "session_id": "event",
        "speaker_id": speaker,
        "original_text": text,
        "start": start,
        "end": end,
        "split": "test",
    }


def test_current_and_future_reference_cannot_change_context():
    old = annotation("Nvidia and CUDA are topics.", start=0, end=6)
    current = annotation()
    future = annotation("SecretTarget", start=17, end=21)
    overlap = annotation("LeakingName", start=7, end=11)
    unrelated = annotation("AnotherName", start=0, end=6, talk="other")
    context, prior = pool.frozen_context(current, [future, overlap, old, unrelated, current])
    changed, _ = pool.frozen_context(
        {**current, "original_text": "InjectedName"}, [future, overlap, old, unrelated]
    )
    assert context == changed
    assert prior == [old]
    assert {t["text"] for t in context["terms"]} == {"Nvidia", "CUDA"}


def test_literal_target_is_scored_only_after_context_freeze():
    prior = annotation("Nvidia", start=0, end=5)
    current = annotation("NVIDIA uses CUDA")
    annotations = {"old": prior, "current": current}
    metadata = [
        {
            "audio_id": "current",
            "raw_text": current["original_text"],
            "speaker_id": "42",
            "is_gold_transcript": True,
        }
    ]
    row = pool.prepare_candidates(metadata, annotations)[0]
    assert row["targets"] == ["NVIDIA"]
    assert [t["text"] for t in row["context"]["terms"]] == ["Nvidia"]
    assert row["context_sha256"] == pool.digest(row["context"])


def test_unspoken_labels_unknown_speakers_and_mirror_drift_are_excluded():
    current = annotation("[Applause] Nvidia")
    meta = {
        "audio_id": "current",
        "raw_text": current["original_text"],
        "speaker_id": "42",
        "is_gold_transcript": True,
    }
    assert pool.prepare_candidates([meta], {"current": current}) == []
    current = annotation()
    assert pool.prepare_candidates([meta], {"current": current}) == []
    assert (
        pool.prepare_candidates(
            [{**meta, "raw_text": current["original_text"], "is_gold_transcript": False}],
            {"current": current},
        )
        == []
    )


def test_speaker_split_is_global_and_outcome_independent():
    assert pool.speaker_split("42") == pool.speaker_split("42")
    assert {pool.speaker_split(str(i)) for i in range(100)} == {"dev", "test"}


def test_build_publish_and_refuse_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "DATA_ROOT", tmp_path)
    speakers = {
        split: next(str(i) for i in range(100) if pool.speaker_split(str(i)) == split)
        for split in ("dev", "test")
    }
    audio = io.BytesIO()
    sf.write(audio, np.zeros(6 * 16000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    meta, annotations = [], []
    for split, speaker in speakers.items():
        for part, text, start, end in (
            ("0", "Nvidia created CUDA", 0, 5),
            ("1", "Nvidia uses CUDA.", 10, 16),
        ):
            uid = f"{split}_{part}"
            annotations.append(
                {
                    "id_": uid,
                    "paragraph_id": split,
                    "session_id": "event",
                    "speaker_id": speaker,
                    "original_text": text,
                    "start_time": str(start),
                    "end_time": str(end),
                    "split": "test",
                }
            )
            if part == "1":
                meta.append(
                    {
                        "audio_id": "event-" + uid,
                        "raw_text": text,
                        "normalized_text": text.lower(),
                        "speaker_id": speaker,
                        "is_gold_transcript": True,
                        "audio": {"bytes": audio.getvalue(), "path": "fixture.wav"},
                    }
                )
    path = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(meta), path)
    annotations_path = tmp_path / "annotations.tsv.gz"
    keys = list(annotations[0])
    with gzip.open(annotations_path, "wt", encoding="utf-8", newline="") as handle:
        handle.write("|".join(keys) + "\n")
        for item in annotations:
            handle.write("|".join(item[k] for k in keys) + "\n")
    root = tmp_path / "pool"
    result = pool.build_talk_pool(root, [path], annotations_path, limit=2)
    assert result["splits"] == {"dev": 1, "test": 1}
    assert result["term_bearing_clips"] == 2
    marker = tmp_path / "run" / "READY.json"
    pool.write_ready(root, marker, result)
    assert json.loads(marker.read_text())["ready"] is True
    assert json.loads(marker.read_text())["manifest"] == str(root / "manifest.jsonl")
    combined = tmp_path / "combined"
    merged = pool.consolidate_pools(combined, [root / "manifest.jsonl"], limit=2)
    assert merged["clips"] == 2
    for context in (root / "contexts").glob("*.json"):
        assert context.read_bytes() == (combined / "contexts" / context.name).read_bytes()
    with pytest.raises(ValueError, match="Duplicate source clip"):
        pool.consolidate_pools(tmp_path / "duplicate", [root / "manifest.jsonl"] * 2, limit=2)
    with pytest.raises(FileExistsError):
        pool.build_talk_pool(root, [path], annotations_path, limit=2)


def test_storage_and_limits_fail_before_build(tmp_path, monkeypatch):
    monkeypatch.setattr(pool, "DATA_ROOT", tmp_path / "allowed")
    with pytest.raises(ValueError, match="must be under"):
        pool.build_talk_pool(tmp_path / "outside", [], Path("missing"), limit=2)
    with pytest.raises(ValueError, match="even integer"):
        pool.build_talk_pool(
            tmp_path / "allowed" / "pool", [], tmp_path / "allowed" / "metadata", limit=3
        )
