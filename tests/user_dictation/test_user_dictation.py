"""Synthetic-only fixtures: label and temporal leakage safeguards."""
import json
import sqlite3
from pathlib import Path

import pytest

from contextvoice.data import user_dictation as ud


def test_parse_time_requires_timezone_and_scales_ms():
    assert ud.parse_time(1791994756710) == 1791994756.71
    assert ud.parse_time("2026-10-14T12:00:00Z") == ud.parse_time("2026-10-14T14:00:00+02:00")
    assert ud.parse_time("2026-10-14T12:00:00") is None
    assert ud.parse_time(float("nan")) is None


def test_private_artifacts_reject_c():
    with pytest.raises(ValueError, match="private_artifacts_require"):
        ud.private_path(Path("C:/forbidden-private-output"))


def test_copied_db_rejects_outside_copy_root(tmp_path, monkeypatch):
    monkeypatch.setattr(ud, "COPY_ROOT", tmp_path / "copies")
    with pytest.raises(ValueError, match="copied_source_root"):
        ud.copied_db(tmp_path / "original.sqlite")


def test_snapshot_copies_before_sqlite_and_preserves_source(tmp_path):
    source = tmp_path / "synthetic_source/state.sqlite"
    source.parent.mkdir()
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE fixture(value TEXT)")
        db.execute("INSERT INTO fixture VALUES ('synthetic only')")
    before = ud.sha256(source)
    root = tmp_path / "copied_t3"
    result = ud.snapshot_t3(source, root)
    assert result['integrity'] == 'quick_check_ok'
    assert result['source_file'] == 'state.sqlite'
    assert ud.sha256(source) == before
    assert ud.snapshot_t3(source, root)['status'] == 'snapshot_exists'


def test_partial_snapshot_without_provenance_is_rejected(tmp_path):
    root = tmp_path / "partial"
    root.mkdir()
    (root / "statev2.snapshot.sqlite").touch()
    with pytest.raises(ValueError, match="integrity_provenance"):
        ud.snapshot_t3(tmp_path / "not_accessed.sqlite", root)


def test_frozen_dates_never_overlap_and_conflict_fails(tmp_path):
    rows = [{"id": str(i), "date": f"2026-10-{i:02d}"} for i in range(1, 11)]
    path = tmp_path / "freeze.json"
    frozen = ud.freeze_splits(rows, path)
    assert list(frozen["date_to_split"].values()).count("test") == 2
    assert frozen["label_selection_used"] is False
    assert ud.freeze_splits(rows, path) == frozen
    with pytest.raises(ValueError, match="frozen_split_conflict"):
        ud.freeze_splits(rows[:-1], path)


def test_prior_context_never_uses_current_future_or_later_edit(tmp_path, monkeypatch):
    monkeypatch.setattr(ud, "COPY_ROOT", tmp_path)
    path = tmp_path / "t3.sqlite"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE projection_thread_messages(message_id TEXT, thread_id TEXT, role TEXT, created_at TEXT, updated_at TEXT, text TEXT)")
        db.executemany("INSERT INTO projection_thread_messages VALUES (?,?,?,?,?,?)", [
            ("prior", "thread", "user", "2026-10-14T12:00:00Z", "2026-10-14T12:00:00Z", "useState in AuthProvider"),
            ("edited", "thread", "assistant", "2026-10-14T12:00:10Z", "2026-10-14T12:02:00Z", "futureEditedSecret"),
            ("current", "thread", "user", "2026-10-14T12:01:00Z", "2026-10-14T12:01:00Z", "currentSentReference"),
            ("future", "thread", "assistant", "2026-10-14T12:02:00Z", "2026-10-14T12:02:00Z", "futureReference"),
        ])
    reader = ud.PriorContext(path)
    context, provenance = reader.context(ud.parse_time("2026-10-14T12:01:00Z"))
    assert provenance["status"] == "inferred_prior_thread"
    assert provenance["messages"] == [{"id": "prior", "created_at": "2026-10-14T12:00:00.000Z"}]
    serialized = json.dumps(context)
    assert "useState" in serialized
    assert "future" not in serialized and "current" not in serialized
    assert provenance["sent_text_as_reference"] is False
    assert reader.context(ud.parse_time("2026-10-14T13:00:00Z"))[0]["snippets"] == []
    reader.close()


def test_control_is_only_provisional():
    assert ud.provisional_control("Please bring some bread home tonight")
    assert not ud.provisional_control("Please rename useState in AuthProvider")
    assert not ud.provisional_control("Please update the model in the repository")
    assert not ud.provisional_control("")


def test_language_strata_are_provisional_and_never_force_english():
    assert ud.detect_language("I want you to bring the bread home")['language'] == "en"
    assert ud.detect_language("Ik wil dat je de nieuwe functie voor mij maakt")['language'] == "nl"
    assert ud.detect_language("Ik wil dat je dit maakt and I want you to update the function")['language'] == "mixed"
    assert ud.detect_language("useState AuthProvider")['language'] == "undetermined"
    assert ud.detect_language("Ik wil dat je de functie maakt")['asr_language_hint'] is None


def test_build_preserves_unchecked_baselines_and_empty_labels(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf
    monkeypatch.setattr(ud, "COPY_ROOT", tmp_path)
    sources = []
    for i in (1, 2):
        audio = tmp_path / f"source{i}.wav"
        sf.write(audio, np.zeros(16000, dtype="float32"), 16000)
        sources.append({"id": f"fixture-{i}", "path": audio, "timestamp": ud.parse_time(f"2026-10-{i:02d}T12:00:00Z"),
            "source": "synthetic", "source_id": str(i), "original_text": "Please bring some bread home tonight",
            "app_output_text": "Synthetic formatted baseline", "timestamp_provenance": "synthetic_fixture"})
    monkeypatch.setattr(ud, "read_sources", lambda copies: (sources, {}))
    result = ud.build(tmp_path, tmp_path / "corpus")
    assert result["items"] == 2
    assert result["gold_labels"] == result["silver_labels"] == 0
    rows = [json.loads(line) for line in (tmp_path / "corpus/manifest.jsonl").read_text().splitlines()]
    assert all(not r["text"] and not r["reference_text"] and not r["target_terms"] for r in rows)
    assert all(r["original_text"] and r["label_tier"] == "pending_silver" for r in rows)
    assert ud.build(tmp_path, tmp_path / "corpus") == result
    rows[0]["text"] = rows[0]["original_text"]
    ud.write_jsonl(tmp_path / "corpus/manifest.jsonl", rows)
    with pytest.raises(ValueError, match="unchecked_baseline"):
        ud.validate(tmp_path / "corpus")
