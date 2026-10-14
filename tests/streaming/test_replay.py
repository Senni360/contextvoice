"""Replay selection and reporting contracts use synthetic metadata only."""

import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from contextvoice.app.streaming import IncrementalCorrectionAdapter
from contextvoice.resolve.incremental import IncrementalResolver
from contextvoice.types import Transcript

replay = runpy.run_path(str(Path(__file__).parents[2] / "scripts" / "streaming_replay.py"))


def test_select_language_strata_on_dev_without_using_labels(tmp_path):
    rows = [
        {"id": "b", "language": "en", "split": "dev", "duration_s": 15, "audio": "b.wav"},
        {"id": "a", "language": "en", "split": "dev", "duration_s": 15, "audio": "a.wav"},
        {"id": "c", "language": "nl", "split": "dev", "duration_s": 20, "audio": "c.wav"},
        {"id": "d", "language": "mixed", "split": "test", "duration_s": 20, "audio": "d.wav"},
        {"id": "e", "language": "undetermined", "split": "dev", "duration_s": 2, "audio": "e.wav"},
    ]
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    chosen = replay["select_rows"](manifest, split="dev", per_language=1, min_s=12, max_s=45)
    assert [r["id"] for r in chosen] == ["a", "c"]
    assert [r["replay_language_group"] for r in chosen] == ["english", "dutch_mixed"]
    assert replay["language_group"]({"language": "mixed"})[0] == "dutch_mixed"


def test_summary_counts_failures_without_scoring_or_printing_text():
    rows = [
        {
            "status": "ok",
            "stop_wall_ms": 100,
            "window_languages": ["nl"],
            "native_worker_closed": True,
            "text": "PRIVATE",
        },
        {
            "status": "ok",
            "stop_wall_ms": 300,
            "window_languages": ["en"],
            "native_worker_closed": True,
        },
        {"status": "failed", "native_worker_closed": True},
    ]
    result = replay["summarize"](rows)
    assert result["attempted"] == 3 and result["completed"] == 2
    assert result["stop_to_returned_text_ms_p50"] == 200
    assert result["stop_to_returned_text_ms_p95"] == 290
    assert result["window_languages"] == {"en": 1, "nl": 1}
    assert "PRIVATE" not in json.dumps(result)


def test_storage_rejects_non_d_paths():
    with pytest.raises(ValueError, match="D:"):
        replay["on_data_drive"](Path(__file__))


def test_adapter_integrates_actual_incremental_resolver_offline():
    calls = []

    def chat(messages, model, **kwargs):
        request = json.loads(messages[-1]["content"])
        calls.append(request)
        return SimpleNamespace(
            text=json.dumps({"tail": request["tail"].upper()}),
            cost_usd=0,
            request_latency_ms=1,
            provider="offline_fixture",
            model=model,
            usage={},
        )

    resolver = IncrementalResolver(allow_cloud=True, chat_fn=chat)
    adapter = IncrementalCorrectionAdapter(resolver)
    assert adapter(Transcript("first chunk"), None, "", False) == "FIRST CHUNK"
    assert adapter(Transcript("last tail"), None, "FIRST CHUNK", True) == "LAST TAIL"
    assert calls == [
        {"left_context": "", "tail": "first chunk"},
        {"left_context": "FIRST CHUNK", "tail": " last tail"},
    ]
    assert adapter.last_result.final
