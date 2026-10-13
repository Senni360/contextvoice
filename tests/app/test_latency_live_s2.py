"""Latency harness contracts with private fixture content; CPU/no live DB."""

import importlib.util
import json
import threading
from pathlib import Path

import pytest

from contextvoice.app.pipeline import ComponentUnavailable
from contextvoice.app.server import LiveT3Context, PreparedT3Context
from contextvoice.app.worker import PipelineWorker
from contextvoice.context.t3 import T3Message, T3ThreadSnapshot
from contextvoice.types import ContextBundle, Term

spec = importlib.util.spec_from_file_location(
    "latency_live", Path(__file__).parents[2] / "scripts/app_latency_live_s2.py"
)
latency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latency)


def snapshot(thread="one"):
    return T3ThreadSnapshot(
        thread_id=thread,
        messages=[
            T3Message("user", f"PrivateFixture{thread} useState"),
            T3Message("assistant", "PrivateLastMessage useEffect"),
        ],
        touched_files=["src/Fixture.tsx"],
        context=ContextBundle(
            terms=[Term(f"PrivateFixture{thread}", ["private fixture"])],
            snippets=["private-chat"],
            summary="private-summary",
        ),
    )


def test_distribution_counts_tail_and_threshold():
    assert latency.distribution([]) == {"n": 0}
    result = latency.distribution([1, 2, 3, 100])
    assert result["p50_ms"] == 2.5
    assert result["p95_ms"] > 50
    assert result["under_50ms_count"] == 3


def test_session_real_payload_counts_detachment_selection_and_expiry(monkeypatch):
    monkeypatch.setattr("sqlite3.connect", lambda *a, **kw: pytest.fail("No DB read allowed"))
    monkeypatch.setattr("shutil.copyfile", lambda *a, **kw: pytest.fail("No DB copy allowed"))
    result = latency.session_measure(snapshot(), snapshot("two"), 5)
    assert result["detached"] and result["selection_update_isolated"]
    assert result["register"]["n"] == result["get"]["n"] == 5
    assert result["original_message_count"] == 2
    assert result["updated_message_count"] == 1
    assert result["missing_get"]["unavailable_count"] == 5
    assert result["expired_get"]["unavailable_count"] == 5
    assert "Private" not in json.dumps(result)
    assert "private-chat" not in json.dumps(result)


def test_actual_audit_does_not_keep_expanded_sql_or_contents(monkeypatch, tmp_path):
    class Connection:
        def set_trace_callback(self, callback):
            callback("SELECT 'private-chat-secret' FROM table")
            callback("PRAGMA table_info(table)")

    monkeypatch.setattr(latency.T3ContextProvider, "_connect", lambda *a: Connection())
    audit = latency.Audit()
    provider = audit.factory(root=tmp_path)
    provider._connect(tmp_path)
    assert provider.select_count == 1
    assert provider.source_mode == "readonly" and provider.busy_timeout_ms == 25
    assert audit.foreground_connects == 1
    with pytest.raises(AssertionError, match="copies prohibited"):
        provider._copy(tmp_path)
    assert audit.copy_attempts == 1
    assert "private-chat-secret" not in json.dumps(audit.rows)
    provider.close()


def test_hotkey_stale_missing_and_held_refresh_do_not_read_database(monkeypatch):
    entered, release = threading.Event(), threading.Event()

    class Provider:
        calls = 0

        def snapshot(self):
            self.calls += 1
            if self.calls > 1:
                entered.set()
                release.wait(5)
            return snapshot()

        def close(self):
            release.set()

    provider = Provider()
    pipeline = latency.make_pipeline(repo_context=False)
    worker = PipelineWorker(pipeline)
    live = LiveT3Context(thread_id="one")
    prepared = PreparedT3Context(
        pipeline, worker, live=live, refresh_interval=60, provider_factory=lambda **kw: provider
    )
    key = prepared.key()
    try:
        prepared.start(key)
        latency.wait_for(lambda: prepared.status(key)["prepared"])
        monkeypatch.setattr("sqlite3.connect", lambda *a, **kw: pytest.fail("No hotkey DB read"))
        monkeypatch.setattr("shutil.copyfile", lambda *a, **kw: pytest.fail("No hotkey DB copy"))
        original, _ = prepared.consume(key)
        original.terms[0].spoken_forms.clear()
        detached, _ = prepared.consume(key)
        assert detached.terms[0].spoken_forms == ["private fixture"]
        prepared.request(key, refresh=True)
        latency.wait_for(entered.is_set)
        assert latency.timed_fetch(lambda: prepared.consume(key), 10)["unavailable_count"] == 0
        assert provider.calls == 2
        prepared.max_age = 1e-9
        with prepared._lock:
            prepared._entries[key]["captured"] -= 1
        assert latency.timed_fetch(lambda: prepared.consume(key), 10)["unavailable_count"] == 10
        assert prepared.status(key)["status"] == "stale"
        missing = prepared.key(thread="missing")
        assert latency.timed_fetch(lambda: prepared.consume(missing), 10)["unavailable_count"] == 10
        assert prepared.status(missing)["status"] == "not_ready"
        assert provider.calls == 2
    finally:
        release.set()
        prepared.close()
        worker.close()
        live.close()
    assert not prepared._thread.is_alive()


def test_failure_timing_counts_only_expected_unavailability():
    def unavailable():
        raise ComponentUnavailable("private error content must not be retained")

    result = latency.timed_fetch(unavailable, 3)
    assert result["n"] == result["unavailable_count"] == 3
    assert "private" not in json.dumps(result)
    with pytest.raises(ValueError):
        latency.timed_fetch(lambda: (_ for _ in ()).throw(ValueError("test")), 1)


def test_loopback_harness_readiness_and_http_privacy(monkeypatch):
    class Provider:
        def __init__(self, audit):
            self.audit = audit

        def snapshot(self):
            if self.audit.hold.is_set():
                self.audit.entered.set()
                self.audit.release.wait(5)
            return snapshot()

        def close(self):
            self.audit.release.set()

    monkeypatch.setattr(latency.Audit, "factory", lambda self, **kw: Provider(self))
    monkeypatch.setattr("sqlite3.connect", lambda *a, **kw: pytest.fail("No DB in fixture HTTP"))
    result = latency.http_measure(None, snapshot(), 3)
    assert result["prepared"]["statuses"] == {"200": 3}
    assert result["session"]["statuses"] == {"200": 3}
    for group in ("missing_session", "stale_prepared", "missing_prepared"):
        assert result[group]["statuses"] == {"503": 3}
        assert result[group]["asr_calls"] == 0
    assert result["closed"]
    assert result["foreground_db_connects"] == result["db_copy_attempts"] == 0
    assert "Private" not in json.dumps(result)
