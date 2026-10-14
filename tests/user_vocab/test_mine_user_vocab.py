"""Unit tests for dictation vocabulary mining (no private data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import mine_user_vocab as miner  # noqa: E402


def test_detect_language_mixed():
    assert miner.detect_language("I want de repo fixen") == "mixed"


def test_detect_language_english():
    assert miner.detect_language("please fix the bug in the handler") == "en"


def test_handy_substitution_finds_use_state():
    pairs = miner.handy_substitutions("rename you state hook", "rename useState hook")
    assert ("you state", "useState") in pairs


def test_extract_terms_camel_and_backtick():
    terms = miner.extract_terms("use `AuthProvider.tsx` with useState")
    assert "useState" in terms
    assert "AuthProvider.tsx" in terms


def test_run_writes_aggregate_stats(tmp_path, monkeypatch):
    data = tmp_path / "data"
    handy = data / "handy"
    handy.mkdir(parents=True)
    db = handy / "history.db"
    import sqlite3

    conn = sqlite3.connect(db)
    conn.execute(
        """
        CREATE TABLE transcription_history (
            id INTEGER PRIMARY KEY, file_name TEXT, timestamp INTEGER,
            saved BOOLEAN, title TEXT, transcription_text TEXT,
            post_processed_text TEXT, post_process_prompt TEXT,
            post_process_requested BOOLEAN
        )
        """
    )
    conn.execute(
        "INSERT INTO transcription_history VALUES (1,'a.wav',1787162395000,0,'t',"
        "'fix you state','fix useState',NULL,0)"
    )
    conn.commit()
    conn.close()

    out = tmp_path / "out"
    monkeypatch.setattr(miner, "_require_d", lambda _p: None)
    stats = miner.run(data, out)
    assert stats["dictation_count"] == 1
    ctx = json.loads((out / "user_vocab.context.json").read_text(encoding="utf-8"))
    assert any(t["text"] == "useState" for t in ctx["terms"])
    sys.path.insert(0, str(ROOT / "src"))
    from contextvoice.context.serialization import from_dict  # noqa: E402

    bundle = from_dict(ctx)
    assert bundle.terms[0].text
