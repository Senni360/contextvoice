import importlib.util
import json
from argparse import Namespace
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def replay():
    path = Path(__file__).resolve().parents[2] / "scripts/acoustic_proposal_replay.py"
    spec = importlib.util.spec_from_file_location("acoustic_proposal_replay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def item(language="en", context=True):
    return {
        "id": "synthetic-public",
        "split": "dev",
        "context_id": "public",
        "context_provenance": {
            "status": "inferred_prior_thread" if context else "no_prior_association",
            "message_count": 1 if context else 0,
            "sent_text_as_reference": False,
        },
        "language": language,
        "audio": "audio/public.wav",
        "source": "handy",
        "original_text": "rename cloud now",
        "transcription_text": "rename cloud now",
        "post_processed_text": "rename Claude now",
    }


def prepare(replay, tmp_path, rows):
    corpus, output = tmp_path / "corpus", tmp_path / "out"
    (corpus / "contexts").mkdir(parents=True)
    (corpus / "manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (corpus / "contexts/public.json").write_text(
        json.dumps({"terms": [{"text": "Claude"}]}), encoding="utf-8"
    )
    return Namespace(
        corpus=str(corpus),
        output=str(output),
        app_baselines=True,
        records=None,
        arm="app-post",
        raw_arm="app-raw",
        split="dev",
        language="all",
        changed_only=True,
        limit=12,
        lock_timeout=0,
        warm_session=False,
        max_wall_seconds=300,
    )


def test_real_audio_loader_tuple_and_saved_raw_post_fields(replay, tmp_path, monkeypatch):
    from contextvoice.eval import runner

    monkeypatch.setattr(runner, "load_audio", lambda path: (np.zeros(10, np.float32), 0.000625))
    calls = []

    class Callback:
        def __call__(self, span):
            return {"accepted": True, "measured": True, "audio_mean_delta": 1.0}

        def summary(self):
            return {
                "statuses": {"supported": 1},
                "measured": 1,
                "total_ms": 10.0,
                "scoring_ms": 3.0,
            }

    def make(audio, raw, engine, **kwargs):
        assert isinstance(audio, np.ndarray) and audio.dtype == np.float32
        calls.append(kwargs["language"])
        return Callback()

    monkeypatch.setattr(replay, "make_proposal_callback", make)
    args = prepare(replay, tmp_path, [item()])
    assert replay.run(args) == 0
    saved = list(replay.rows(Path(args.output) / "records.jsonl"))
    assert len(saved) == 2 and calls == ["en"]
    assert saved[0]["metadata"]["transcription_text"] == "rename cloud now"
    assert saved[0]["metadata"]["post_processed_text"] == "rename Claude now"
    assert saved[1]["reference_exclude_families"] == ["app", "whisper"]
    assert saved[1]["client_latency_ms"] >= 10
    summary = json.loads((Path(args.output) / "summary.json").read_text())
    assert summary["measured_acoustic_component_ms"]["n"] == 1
    assert summary["measured_forced_scoring_ms"]["p50"] == 3.0


def test_no_prior_context_excluded_before_gate_or_audio(replay, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("must not infer with future/absent context")

    monkeypatch.setattr(replay, "make_proposal_callback", fail)
    args = prepare(replay, tmp_path, [item(context=False)])
    assert replay.run(args) == 0
    summary = json.loads((Path(args.output) / "summary.json").read_text())
    assert summary["context_coverage"]["excluded_no_prior_context"] == 1
    assert summary["selection"]["selected"] == 0


def test_mixed_language_keeps_denominator_and_skips_english_gate(replay, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("must not force English")

    monkeypatch.setattr(replay, "make_proposal_callback", fail)
    args = prepare(replay, tmp_path, [item(language="mixed")])
    assert replay.run(args) == 0
    saved = list(replay.rows(Path(args.output) / "records.jsonl"))
    assert len(saved) == 2 and all(r["status"] == "skipped" for r in saved)
    assert all(r["text"] == "rename cloud now" for r in saved)
    assert "whisper" in saved[1]["reference_exclude_families"]


def test_failed_records_keep_acoustic_engine_exclusion_and_sanitize(replay, tmp_path, monkeypatch):
    from contextvoice.eval import runner

    def fail(*args, **kwargs):
        raise RuntimeError("private-failure-sentinel")

    monkeypatch.setattr(runner, "load_audio", fail)
    args = prepare(replay, tmp_path, [item()])
    assert replay.run(args) == 1
    saved = list(replay.rows(Path(args.output) / "records.jsonl"))
    assert all(r["status"] == "failed" for r in saved)
    assert "whisper" in saved[1]["reference_exclude_families"]
    assert "private-failure-sentinel" not in json.dumps(saved)


def test_warm_session_releases_model_on_exception_and_publishes_closed_pid(replay, tmp_path):
    class Engine:
        active = False

        @contextmanager
        def session(self):
            self.active = True
            try:
                yield self
            finally:
                self.active = False

    engine = Engine()
    with pytest.raises(RuntimeError), replay.replay_session(engine, tmp_path, warm=True) as state:
        assert engine.active and state["startup_ms"] >= 0
        raise RuntimeError("public synthetic failure")
    assert not engine.active
    saved = json.loads((tmp_path / "process.json").read_text())
    assert saved["status"] == "closed" and saved["retained_session"] is False
    assert saved["pid"] > 0
