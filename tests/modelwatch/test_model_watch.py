"""Offline tests for scripts/analytics/model_watch.py (no network, no GPU)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "analytics" / "model_watch.py"


def load_module():
    spec = importlib.util.spec_from_file_location("model_watch", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def entry(mid, **over):
    base = {
        "id": mid,
        "name": mid,
        "created": 1790000000,
        "context_length": 32000,
        "architecture": {"modality": "text->text", "input_modalities": ["text"], "output_modalities": ["text"]},
        "pricing": {"prompt": "0.000001", "completion": "0.000002"},
        "supported_parameters": ["response_format", "tools"],
    }
    base.update(over)
    return base


def audio_entry(mid, **over):
    over.setdefault(
        "architecture",
        {"modality": "audio->text", "input_modalities": ["text", "audio"], "output_modalities": ["text"]},
    )
    return entry(mid, **over)


def stt_entry(mid, price="0.00003"):
    return entry(
        mid,
        architecture={"modality": "audio->transcription", "input_modalities": ["audio"], "output_modalities": ["transcription"]},
        pricing={"prompt": price, "completion": "0"},
        supported_parameters=[],
    )


def test_buckets_split_transcription_audio_and_correction():
    mw = load_module()
    chat = [
        audio_entry("google/gemini-9-flash"),
        entry("somevendor/cheap-mini", pricing={"prompt": "0.0000002", "completion": "0.0000005"}),
        entry("somevendor/huge-pro", pricing={"prompt": "0.000005", "completion": "0.000015"}),
    ]
    stt = [stt_entry("acme/scribe-9")]
    snapshot = mw.build_snapshot(chat, stt, "2026-10-14")
    assert snapshot["buckets"]["transcription"] == ["acme/scribe-9"]
    assert snapshot["buckets"]["audio_chat"] == ["google/gemini-9-flash"]
    assert snapshot["buckets"]["correction_llm"] == ["somevendor/cheap-mini"]


def test_diff_detects_new_removed_and_price_change(tmp_path):
    mw = load_module()
    old = mw.build_snapshot([entry("vendor/keep"), entry("vendor/gone")], [], "2026-10-07")
    (tmp_path / "snapshot-2026-10-07.json").write_text(json.dumps(old), encoding="utf-8")
    new = mw.build_snapshot(
        [
            entry("vendor/keep", pricing={"prompt": "0.000002", "completion": "0.000002"}),
            entry("vendor/fresh", pricing={"prompt": "0.0000002", "completion": "0.0000005"}),
        ],
        [stt_entry("acme/scribe-9")],
        "2026-10-14",
    )
    _, loaded = mw.previous_snapshot(tmp_path, "2026-10-14")
    assert loaded["date"] == "2026-10-07"
    diff = mw.diff_snapshots(loaded, new)
    assert "vendor/fresh" in diff["new"] and "acme/scribe-9" in diff["new"]
    assert diff["removed"] == ["vendor/gone"]
    assert [c["id"] for c in diff["price_changes"]] == ["vendor/keep"]


def test_report_lists_new_candidates_with_params(tmp_path):
    mw = load_module()
    old = mw.build_snapshot([], [], "2026-10-07")
    new = mw.build_snapshot([], [stt_entry("acme/scribe-9")], "2026-10-14")
    diff = mw.diff_snapshots(old, new)
    report = tmp_path / "report-2026-10-14.md"
    mw.write_report(new, diff, report)
    text = report.read_text(encoding="utf-8")
    assert "acme/scribe-9" in text
    assert "response_format" in text or "params=" in text
    assert "ctx=" in text


def test_previous_snapshot_none_on_first_run(tmp_path):
    mw = load_module()
    path, old = mw.previous_snapshot(tmp_path, "2026-10-14")
    assert path is None and old is None
    new = mw.build_snapshot([], [], "2026-10-14")
    diff = mw.diff_snapshots(old, new)
    assert diff["baseline"] is None and diff["removed"] == []
