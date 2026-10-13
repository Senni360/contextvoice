import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from contextvoice.asr.cloud import GeminiAudioEngine, HARD_CLOUD_SPEND_TAG
from contextvoice.types import Transcript


def test_hard_tag_has_cumulative_cap_and_low_reasoning():
    seen = []
    engine = GeminiAudioEngine(allow_cloud=True, spend_tag=HARD_CLOUD_SPEND_TAG,
                              budget_usd=2, chat_fn=lambda *a, **kw: seen.append(kw) or
                              SimpleNamespace(text="HTTP", usage={}, cost_usd=0))
    engine.transcribe(np.zeros(160, dtype=np.float32))
    assert seen[0]["tag"] == "s2-hard-cloud"
    assert seen[0]["budget_usd"] == 2
    assert seen[0]["reasoning"] == {"effort": "low"}
    with pytest.raises(ValueError):
        GeminiAudioEngine(allow_cloud=True, spend_tag=HARD_CLOUD_SPEND_TAG, budget_usd=2.01)
    with pytest.raises(ValueError):
        GeminiAudioEngine(allow_cloud=True, spend_tag="fresh-budget")


def test_frozen_selector_full_fa_and_three_failure_stop(tmp_path, monkeypatch):
    module = runpy.run_path(str(Path(__file__).parents[2] / "scripts/asr_cloud_s2.py"))
    main = module["main"]
    sf.write(tmp_path / "clip.wav", np.zeros(160, dtype=np.float32), 16000)
    rows = [{"id": str(i), "audio": "clip.wav", "text": "HTTP works",
             "target_terms": ["HTTP"], "split": "test"} for i in range(5)]
    manifest, inventory, assignment = [tmp_path / f for f in
                                     ("manifest.jsonl", "fa.jsonl", "sources.json")]
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    inventory.write_text("".join(json.dumps({"id": r["id"],
                         "context_terms": ["HTTP", "Python"]}) + "\n" for r in rows))
    assignment.write_text('{"seed":20261013}')
    calls = []

    class Fake:
        max_audio_seconds = 120
        last_cost_usd = 0

        def __init__(self, *a, **kw):
            assert kw["spend_tag"] == "s2-hard-cloud" and kw["budget_usd"] == 2

        def transcribe(self, *a):
            calls.append(1)
            if len(calls) == 1:
                return Transcript("HTTP works Python", engine="fake")
            raise TimeoutError("do not export private provider exception")

    monkeypatch.setitem(main.__globals__, "GeminiAudioEngine", Fake)
    monkeypatch.setitem(main.__globals__, "spend_snapshot", lambda: {"recorded_reserved_usd": 0})
    args = ["--manifest", str(manifest), "--dataset", "hard-human",
            "--source-assignment", str(assignment), "--fa-inventory", str(inventory),
            "--split", "test", "--out", str(tmp_path / "out"), "--allow-cloud"]
    assert main(args) == 1
    assert len(calls) == 4  # one success then three failures; fifth is never dispatched
    output = tmp_path / "out"
    hypotheses = [json.loads(l) for l in (output / "hypotheses.jsonl").read_text().splitlines()]
    assert all(r["dataset"] == "hard-human" for r in hypotheses)
    assert hypotheses[-1]["timings_ms"]["asr"] is None
    assert hypotheses[-1]["heard_text"] is None and not hypotheses[-1]["dispatched"]
    report = json.loads((output / "summary.json").read_text())["results"]
    assert report["target_hits"] == 1 and report["target_count"] == 5
    assert report["term_fa_successful"] == 1 and report["term_fa"] is None
    assert report["term_fa_unknown_rows"] == 4 and report["latency_n"] == 1
    assert report["word_errors"] == 9 and report["reference_words"] == 10
    assert "private provider" not in (output / "hypotheses.jsonl").read_text()
    with pytest.raises(SystemExit):
        main(args)


def test_spend_snapshot_keeps_unresolved_reservations(tmp_path, monkeypatch):
    from contextvoice import llm
    module = runpy.run_path(str(Path(__file__).parents[2] / "scripts/asr_cloud_s2.py"))
    ledger = tmp_path / "ledger.jsonl"
    entries = [{"tag": "s2-hard-cloud", "request_id": "a", "status": "reserved", "cost_usd": .1},
               {"tag": "s2-hard-cloud", "request_id": "a", "status": "settled", "cost_usd": -.08},
               {"tag": "s2-hard-cloud", "request_id": "b", "status": "reserved", "cost_usd": .1}]
    ledger.write_text("".join(json.dumps(r) + "\n" for r in entries))
    monkeypatch.setattr(llm, "LEDGER", ledger)
    report = module["spend_snapshot"]()
    assert report["settled_usd"] == pytest.approx(.02)
    assert report["unresolved_reserved_usd"] == .1
    assert report["recorded_reserved_usd"] == pytest.approx(.12)
    assert report["unresolved_requests"] == 1


def test_atomic_summary_retries_local_file_only(tmp_path, monkeypatch):
    module = runpy.run_path(str(Path(__file__).parents[2] / "scripts/asr_cloud_s2.py"))
    original = Path.replace
    attempts = []

    def replace(path, target):
        attempts.append(1)
        if len(attempts) < 3:
            raise PermissionError("temporary reader")
        return original(path, target)

    monkeypatch.setattr(Path, "replace", replace)
    module["write_json"](tmp_path / "summary.json", {"rows": 209})
    assert len(attempts) == 3
    assert json.loads((tmp_path / "summary.json").read_text()) == {"rows": 209}
