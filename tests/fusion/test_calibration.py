"""Selection must balance false insertions, terms and WER without inference."""

import hashlib
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "fusion_calibrate.py"
_API = runpy.run_path(str(_SCRIPT))


def test_selection_rejects_term_gain_at_expense_of_false_terms_or_wer():
    baseline = {"target_hits": 2, "negative_false_terms": 0, "false_terms": 0, "word_errors": 12}
    safe = dict(baseline, target_hits=4, word_errors=10)
    risky = dict(baseline, target_hits=8, negative_false_terms=1, false_terms=1)
    worse_wer = dict(baseline, target_hits=8, word_errors=13)
    key = _API["selection_key"]
    assert key(safe, baseline, 1) < key(risky, baseline, 0)
    assert key(safe, baseline, 1) < key(worse_wer, baseline, 0)


def test_acoustic_grid_is_predeclared_and_preserves_alias_guard():
    grid = _API["threshold_grid"]()
    assert len(grid) == 32
    assert (
        len(
            {
                (
                    c.max_asr_confidence,
                    c.max_phone_distance,
                    c.min_replace_score,
                    c.min_phone_coverage,
                    c.min_acoustic_gain,
                )
                for c in grid
            }
        )
        == 32
    )
    assert all(c.mode == "conservative" and "use state" in c.ambiguous_spoken_forms for c in grid)


def test_dev_record_loader_excludes_test_and_checks_actual_phone_audio_hash(tmp_path):
    audio = tmp_path / "dev.wav"
    audio.write_bytes(b"fixture audio bytes; no recognition")
    records = tmp_path / "source.jsonl"
    records.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"id": "dev", "transcript": {"text": "cloud"}},
                {"id": "test", "transcript": {"text": "DO NOT LOAD"}},
            ]
        )
    )
    manifest = {
        "dev": {"split": "dev", "audio": audio.name},
        "test": {"split": "test", "audio": "does-not-exist.wav"},
    }
    phones_dir = tmp_path / "phones"
    phones_dir.mkdir()
    path = phones_dir / "dev.json"
    path.write_text(json.dumps({"id": "dev", "audio_sha256": "wrong"}))
    args = SimpleNamespace(
        recordings=[records],
        source_variant=None,
        phase="dev",
        dataset=tmp_path,
        phones_dir=phones_dir,
        output=tmp_path / "report.json",
    )
    with pytest.raises(ValueError, match="phone/audio mismatch"):
        _API["load_records"](args, manifest)
    path.write_text(
        json.dumps(
            {
                "id": "dev",
                "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                "model_id": "test fixture",
                "model_revision": "test fixture",
                "phones": {"phones": [], "engine": "test fixture"},
            }
        )
    )
    loaded, _ = _API["load_records"](args, manifest)
    assert [r["id"] for r in loaded] == ["dev"]


def test_frozen_config_roundtrip_keeps_phrase_risk_guard():
    config = _API["config_from_dict"]({"ambiguous_spoken_forms": ["use state", "user name"]})
    assert config.ambiguous_spoken_forms == ("use state", "user name")
