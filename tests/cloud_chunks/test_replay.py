import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "cloud_chunks_replay", Path(__file__).parents[2]/"scripts"/"cloud_chunks_replay.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def test_frozen_selection_language_split_length_priority_control():
    def row(item_id, split="dev", language="en", duration=10, control=False):
        return {"id": item_id, "split": split, "language": language, "duration_s": duration,
                    "control_candidate": control}
    rows = [row("outside", split="test"), row("short", duration=2),
            row("ordinary"), row("priority"), row("control", control=True),
            row("dutch", language="nl"), row("unknown", language="undetermined")]
    chosen = replay.select(rows, "dev", 2, 6, 30, {"priority"})
    assert [r["id"] for r in chosen] == ["priority", "control", "dutch", "unknown"]
    assert [r["id"] for r in replay.select(rows, "dev", 2, 1, 30, set(), ["unknown"])] == ["unknown"]
    with pytest.raises(ValueError, match="insufficient"):
        replay.select(rows, "test", 2, 6, 30, set(), ["unknown"])


def test_summary_does_not_hide_failure_or_count_censored_latency():
    records = [{"status": "ok", "stop_wall_ms": 1000, "worker_closed": True, "all_audio_paced": True,
                    "calls": [{"status": "ok", "timestamps": "validated", "language": "nld", "cost_usd": .001}]},
               {"status": "failed", "stop_wall_ms": 45000, "worker_closed": False, "all_audio_paced": False,
                    "calls": [{"status": "failed"}]}]
    records[0]["text"] = "synthetic-private-sentinel"
    aggregate = replay.summarize(records)
    assert aggregate["attempted"] == 2 and aggregate["completed"] == 1
    assert aggregate["failed_asr_calls"] == 1 and aggregate["timestamped_calls"] == 1
    assert aggregate["stop_to_backend_text_ms_p95"] == 1000
    assert not aggregate["all_workers_closed"]
    assert "synthetic-private-sentinel" not in str(aggregate)


def test_private_path_rejects_c():
    with pytest.raises(ValueError, match="D:"):
        replay.private_path("C:/private-output.json")


def test_pacing_uses_sample_clock_and_cleans_session(monkeypatch):
    clock = [0.0]
    class FakeStream:
        def __init__(self, *a, **k):
            self.push_times = []
            self.closed = 0
            streams.append(self)
        def snapshot(self):
            return type("Snapshot", (), {"state": "recording"})()
        def push(self, audio):
            self.push_times.append(clock[0])
        def stop(self, timeout):
            clock[0] += .125
            return "result"
        def wait_closed(self, timeout):
            self.closed += 1
            return True
        def cancel(self):
            self.cancelled = True
    streams = []
    monkeypatch.setattr(replay, "StreamingSession", FakeStream)
    monkeypatch.setattr(replay.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(replay.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0]+seconds))
    result, _, stop_ms, _, closed, paced = replay.replay(np.zeros(3200), None, None, .1, 3)
    assert result == "result" and stop_ms == 125 and closed and paced
    assert streams[0].push_times == [.1, .2]
    assert streams[0].cancelled and streams[0].closed == 2
