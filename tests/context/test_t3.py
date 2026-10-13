"""Offline provider checks against small real SQLite/WAL fixtures on D:."""

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from contextvoice.context import t3
from contextvoice.context.t3 import T3ContextProvider, collect_t3_context


def database(root, *, v2=True, wal=False):
    userdata = root / "userdata"
    userdata.mkdir(parents=True)
    path = userdata / ("statev2.sqlite" if v2 else "state.sqlite")
    db = sqlite3.connect(path)
    if wal:
        db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE projection_projects(project_id TEXT PRIMARY KEY, workspace_root TEXT);
        INSERT INTO projection_projects VALUES('p','C:\\repo');
    """)
    prefix = "orchestration_v2_projection_" if v2 else "projection_"
    db.execute(
        f"CREATE TABLE {prefix}threads(thread_id TEXT PRIMARY KEY, project_id TEXT, title TEXT, updated_at TEXT, deleted_at TEXT, archived_at TEXT, "
        + (
            "payload_json TEXT)"
            if v2
            else "worktree_path TEXT, settled_at TEXT, settled_override TEXT)"
        )
    )
    if v2:
        db.executescript("""
            CREATE TABLE orchestration_v2_projection_messages(message_id TEXT PRIMARY KEY, thread_id TEXT, role TEXT, created_at TEXT, payload_json TEXT);
            CREATE INDEX messages_thread ON orchestration_v2_projection_messages(thread_id,created_at);
            CREATE TABLE orchestration_v2_projection_turn_items(thread_id TEXT, type TEXT, ordinal INTEGER, payload_json TEXT);
            CREATE TABLE orchestration_v2_projection_checkpoints(thread_id TEXT, captured_at TEXT, payload_json TEXT);
            CREATE INDEX items_thread ON orchestration_v2_projection_turn_items(thread_id,ordinal);
            CREATE INDEX checkpoints_thread ON orchestration_v2_projection_checkpoints(thread_id);
        """)
    else:
        db.executescript("""
            CREATE TABLE projection_thread_messages(message_id TEXT PRIMARY KEY, thread_id TEXT, role TEXT, created_at TEXT, text TEXT);
            CREATE TABLE projection_turns(thread_id TEXT, requested_at TEXT, checkpoint_files_json TEXT);
            CREATE INDEX legacy_messages_thread ON projection_thread_messages(thread_id,created_at,message_id);
            CREATE INDEX legacy_turns_thread ON projection_turns(thread_id);
        """)
    db.commit()
    return path, db


def thread(db, identifier="parent", updated="2026-10-13T14:00:00Z", *, v2=True, **metadata):
    if v2:
        db.execute(
            "INSERT INTO orchestration_v2_projection_threads VALUES(?,?,?,?,?,?,?)",
            (
                identifier,
                "p",
                metadata.pop("title", "Improve AuthProvider"),
                updated,
                metadata.pop("deleted_at", None),
                metadata.pop("archived_at", None),
                json.dumps(metadata),
            ),
        )
    else:
        db.execute(
            "INSERT INTO projection_threads VALUES(?,?,?,?,?,?,?,?,?)",
            (
                identifier,
                "p",
                metadata.get("title", "Improve AuthProvider"),
                updated,
                metadata.get("deleted_at"),
                metadata.get("archived_at"),
                metadata.get("worktree_path"),
                metadata.get("settled_at"),
                metadata.get("settled_override"),
            ),
        )


def message(
    db,
    identifier="m1",
    thread_id="parent",
    text="Use `useAuthState` in AuthProvider.tsx",
    role="user",
    created="2026-10-13T14:00:00Z",
    *,
    v2=True,
):
    prefix = "orchestration_v2_projection_messages" if v2 else "projection_thread_messages"
    db.execute(
        f"INSERT INTO {prefix} VALUES(?,?,?,?,?)",
        (identifier, thread_id, role, created, json.dumps({"text": text}) if v2 else text),
    )


def provider(root, **kwargs):
    parent = root.parent.parent if root.name == "userdata" else root.parent
    kwargs.setdefault("source_mode", "copy")
    return T3ContextProvider(root, snapshot_dir=parent / "snapshots", **kwargs)


def test_v2_paths_messages_touched_files_and_terms(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(
        db,
        worktreePath=r"C:\repo-wt",
        title="Improve `AuthProvider`",
        ignoredState="UnrelatedPayload" * 10000,
    )
    message(db, "a", text="Use `useAuthState`.", created="2026-10-13T14:00:00Z")
    message(
        db, "b", text="Update HTTPClient too.", role="assistant", created="2026-10-13T14:01:00Z"
    )
    message(db, "c", text="ForbiddenToolTerm", role="tool")
    db.execute(
        "INSERT INTO orchestration_v2_projection_turn_items VALUES(?,?,?,?)",
        (
            "parent",
            "file_change",
            1,
            json.dumps(
                {"fileName": r"C:\repo-wt\src\AuthProvider.tsx", "diffStr": "SECRET_DIFF_TERM"}
            ),
        ),
    )
    db.execute(
        "INSERT INTO orchestration_v2_projection_checkpoints VALUES(?,?,?)",
        (
            "parent",
            "2026-10-13T14:02:00Z",
            json.dumps(
                {"files": [{"path": "src/HTTPClient.ts", "kind": "modified"}, {"path": ".env"}]}
            ),
        ),
    )
    db.commit()
    db.close()
    original_loads = json.loads

    def bounded_loads(value):
        assert "ignoredState" not in value, "do not decode whole thread payloads in Python"
        return original_loads(value)

    monkeypatch.setattr(t3.json, "loads", bounded_loads)
    with provider(root) as p:
        result = p.snapshot()
    assert result.thread_id == "parent"
    assert result.project_path == result.worktree_path == r"C:\repo-wt"
    assert result.workspace_root == r"C:\repo"
    assert [m.message_id for m in result.messages] == ["a", "b"]
    assert result.touched_files == ["src/AuthProvider.tsx", "src/HTTPClient.ts"]
    terms = {term.text for term in result.context.terms}
    assert {"useAuthState", "HTTPClient", "AuthProvider.tsx", "HTTPClient.ts"} <= terms
    assert not {"ForbiddenToolTerm", "SECRET_DIFF_TERM"} & terms
    assert result.selection == "inferred_recent" and result.is_active is None
    assert "UI selection unknown" in result.context.summary
    assert len(result.revision) == 64 and result.version == result.revision


@pytest.mark.parametrize("source_mode", ["copy", "readonly"])
def test_recent_ignores_workers_children_archived_deleted_and_background_updates(
    tmp_path, source_mode
):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db, "parent", updated="2026-10-13T14:01:00Z", lastVisitedAt="2026-10-13T14:00:00Z")
    message(db)
    thread(db, "background", updated="2026-10-13T19:00:00Z")
    message(db, "old", "background", created="2026-10-12T14:00:00Z")
    thread(
        db,
        "worker",
        updated="2026-10-13T20:00:00Z",
        lineage={"relationshipToParent": "subagent", "parentThreadId": "parent"},
    )
    thread(db, "child", updated="2026-10-13T21:00:00Z", lineage={"parentThreadId": "parent"})
    thread(db, "thread:delegated-task:unknown", updated="2026-10-13T21:30:00Z")
    thread(db, "archived", updated="2026-10-13T22:00:00Z", archived_at="now")
    thread(db, "deleted", updated="2026-10-13T23:00:00Z", deleted_at="now")
    db.commit()
    db.close()
    with provider(root, source_mode=source_mode) as p:
        assert p.snapshot().thread_id == "parent"
    with provider(root, source_mode=source_mode, thread_id="worker") as p:
        result = p.snapshot()
        assert result.thread_id == "worker" and result.selection == "explicit_thread"
        assert result.is_active is None
    with provider(root, source_mode=source_mode, thread_id="missing") as p:
        result = p.snapshot()
        assert result.thread_id is None and result.context.terms == []
        assert "thread_not_found" in result.warnings


@pytest.mark.parametrize("source_mode", ["copy", "readonly"])
def test_unsettled_preferred_but_settled_recent_remains_a_fallback(tmp_path, source_mode):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db, "settled", updated="2026-10-13T20:00:00Z", settledAt="now")
    thread(db, "unsettled", settledAt="old", settledOverride="unsettled")
    db.commit()
    with provider(root, source_mode=source_mode) as p:
        assert p.snapshot().thread_id == "unsettled"
        db.execute("DELETE FROM orchestration_v2_projection_threads WHERE thread_id='unsettled'")
        db.commit()
        assert p.snapshot().thread_id == "settled"
    db.close()


def test_legacy_database_and_worktree(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root, v2=False)
    thread(db, v2=False, worktree_path=r"C:\legacy-wt")
    message(db, v2=False)
    db.execute(
        "INSERT INTO projection_turns VALUES(?,?,?)",
        ("parent", "now", json.dumps([{"path": "src/Legacy.py"}])),
    )
    db.commit()
    db.close()
    with provider(root / "userdata", thread_id="parent") as p:
        result = p.snapshot()
    assert result.project_path == r"C:\legacy-wt"
    assert result.touched_files == ["src/Legacy.py"]
    assert "useAuthState" in {term.text for term in result.context.terms}


def test_source_never_connected_or_changed_and_live_wal_visible(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    source, db = database(root, wal=True)
    thread(db)
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    # This committed message exists only in the WAL, with the writer open.
    message(db, text="FreshWalTerm")
    db.commit()
    files = [source, Path(str(source) + "-wal"), Path(str(source) + "-shm")]
    before = {p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    original = sqlite3.connect
    connected = []

    def guard(path, *args, **kwargs):
        assert "snapshots" in str(path)
        assert "mode=ro" in str(path)
        connected.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(t3.sqlite3, "connect", guard)
    with T3ContextProvider(source, source_mode="copy", snapshot_dir=tmp_path / "snapshots") as p:
        first = p.snapshot()
        second = p.snapshot()
        assert not first.cache_hit and first.cache_status == "database_copy"
        assert second.cache_hit and second.cache_status == "wal_refresh"
        assert first.revision == second.revision
        assert second.messages[0].text == "FreshWalTerm"
        assert set(second.timings) == {"copy_ms", "read_ms", "total_ms"}
        assert all(value >= 0 for value in second.timings.values())
        assert p._temp is not None
        directory = Path(p._temp.name)
    assert not directory.exists() and len(connected) == 2
    assert before == {
        p: (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files
    }
    db.close()


def test_new_wal_message_refreshes_revision_without_base_copy(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root, wal=True)
    thread(db)
    message(db)
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    with provider(root) as p:
        first = p.snapshot()
        message(db, "new", text="FreshContextTerm", created="2026-10-13T14:03:00Z")
        db.commit()
        second = p.snapshot()
        assert second.cache_hit
        assert first.revision != second.revision
        assert second.messages[-1].text == "FreshContextTerm"
    db.close()


def test_wal_append_during_copy_is_a_consistent_prefix(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    _, db = database(root, wal=True)
    thread(db)
    message(db)
    db.commit()
    db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    message(db, "before", text="BeforeCopyTerm", created="2026-10-13T14:01:00Z")
    db.commit()
    original = t3._copy_prefix
    appended = False

    def append_after_copy(source, target, size, *, check):
        nonlocal appended
        original(source, target, size, check=check)
        if source.name.endswith("-wal") and not appended:
            appended = True
            message(db, "after", text="AfterCopyTerm", created="2026-10-13T14:02:00Z")
            db.commit()

    monkeypatch.setattr(t3, "_copy_prefix", append_after_copy)
    with provider(root) as p:
        first = p.snapshot()
        second = p.snapshot()
    assert first.messages[-1].text == "BeforeCopyTerm"
    assert second.messages[-1].text == "AfterCopyTerm"
    assert second.cache_hit and first.revision != second.revision
    db.close()


def test_checkpoint_forces_base_recopy(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root, wal=True)
    thread(db)
    message(db)
    db.commit()
    with provider(root) as p:
        first = p.snapshot()
        message(db, "after", text="CheckpointedTerm", created="2026-10-13T14:03:00Z")
        db.commit()
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        second = p.snapshot()
    assert not second.cache_hit and second.cache_status == "database_copy"
    assert second.messages[-1].text == "CheckpointedTerm"
    assert first.revision != second.revision
    db.close()


def test_malformed_projection_payload_is_skipped_without_losing_thread(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db)
    message(db)
    message(db, "broken", created="2026-10-13T14:01:00Z")
    db.execute(
        "UPDATE orchestration_v2_projection_messages SET payload_json='{' WHERE message_id='broken'"
    )
    db.execute(
        "INSERT INTO orchestration_v2_projection_turn_items VALUES('parent','file_change',1,'{')"
    )
    db.execute("INSERT INTO orchestration_v2_projection_checkpoints VALUES('parent','now','{')")
    db.commit()
    db.close()
    with provider(root) as p:
        result = p.snapshot()
    assert result.thread_id == "parent"
    assert len(result.messages) == 1 and result.messages[0].message_id == "m1"
    assert result.touched_files == []


@pytest.mark.parametrize(
    "secret",
    [
        'OPENROUTER_API_KEY="SyntheticForbiddenValue"',
        '"access_token": {"nested": "SyntheticForbiddenValue"}',
        "password: |\n  SyntheticForbiddenValue\n",
        "Authorization: Bearer SyntheticForbiddenValue",
        "Cookie: session=SyntheticForbiddenValue",
        "-----BEGIN PRIVATE KEY-----\nSyntheticForbiddenValue",
        "https://user:SyntheticForbiddenValue@example.com",
        "github_pat_SyntheticForbiddenValue",
        "sk-SyntheticForbiddenValue",
        "eyJSyntheticForbiddenValue.ABCD.EFGH",
    ],
)
def test_redaction_covers_all_public_context_fields_and_repr(tmp_path, secret):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db, title=secret)
    message(db, text=secret + "\nKeep `SafeContextTerm`")
    db.commit()
    db.close()
    with provider(root) as p:
        result = p.snapshot()
    assert "SyntheticForbiddenValue" not in str(result.context)
    assert "SyntheticForbiddenValue" not in result.title
    assert all("SyntheticForbiddenValue" not in m.text for m in result.messages)
    assert "SafeContextTerm" not in repr(result)
    assert all("SafeContextTerm" not in repr(m) for m in result.messages)


def test_message_limits_keep_latest_turns_with_chronological_output(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db)
    for i in range(6):
        message(db, str(i), text=f"Term{i}LongValue", created=f"2026-10-13T14:0{i}:00Z")
    db.commit()
    db.close()
    with provider(
        root, max_messages=3, max_message_chars=10, max_total_message_chars=15, max_terms=3
    ) as p:
        result = p.snapshot()
    assert [m.message_id for m in result.messages] == ["4", "5"]
    assert sum(len(m.text) for m in result.messages) == 15
    assert len(result.context.terms) <= 3
    assert "messages_truncated" in result.warnings


def test_file_paths_are_metadata_only_and_sensitive_paths_excluded(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db)
    files = [
        "../escape.py",
        r"C:\repo\.env.local",
        "credentials.json",
        "id_rsa",
        "src/Okay.ts",
        "src/Okay.ts",
    ]
    db.execute(
        "INSERT INTO orchestration_v2_projection_checkpoints VALUES(?,?,?)",
        ("parent", "now", json.dumps({"files": files})),
    )
    db.commit()
    db.close()
    with provider(root) as p:
        assert p.snapshot().touched_files == ["src/Okay.ts"]


def test_missing_corrupt_and_unsupported_databases_fail_with_codes(tmp_path):
    root = tmp_path / "t3"
    with provider(root) as p:
        assert p.snapshot().warnings == ["database_not_found"]
    root.mkdir()
    (root / "statev2.sqlite").write_bytes(b"not sqlite")
    with provider(root) as p:
        assert p.snapshot().warnings == ["database_unreadable"]
    (root / "statev2.sqlite").unlink()
    with sqlite3.connect(root / "statev2.sqlite") as db:
        db.execute("CREATE TABLE unfamiliar_schema(x TEXT)")
    with provider(root) as p:
        assert p.snapshot().warnings == ["no_recent_thread"]


def test_copy_race_retries_then_fails_empty_without_stale_context(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db)
    message(db)
    db.commit()
    db.close()
    with provider(root, copy_attempts=2) as p:
        assert p.snapshot().thread_id == "parent"
        original = t3._signature
        calls = 0

        def changing(path):
            nonlocal calls
            calls += 1
            sig = original(path)
            return (*sig[:-1], calls)

        monkeypatch.setattr(t3, "_signature", changing)
        result = p.snapshot()
        assert result.thread_id is None and result.messages == []
        assert result.warnings == ["snapshot_busy"]
        assert calls == 4


def test_busy_current_database_does_not_follow_stale_legacy(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    _, current = database(root)
    thread(current)
    current.commit()
    current.close()
    legacy = sqlite3.connect(root / "userdata/state.sqlite")
    legacy.execute("CREATE TABLE projection_threads(thread_id TEXT)")
    legacy.commit()
    legacy.close()
    with provider(root) as p:
        calls = []

        def busy(path):
            calls.append(path.name)
            raise t3._CopyChanged()

        monkeypatch.setattr(p, "_copy", busy)
        result = p.snapshot()
    assert calls == ["statev2.sqlite"]
    assert result.selection == "unavailable" and result.warnings == ["snapshot_busy"]


@pytest.mark.parametrize("source_mode", ["copy", "readonly"])
def test_explicit_deleted_v2_thread_is_not_resurrected_from_legacy_projection(
    tmp_path, source_mode
):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db, deleted_at="now")
    db.execute(
        "CREATE TABLE projection_threads(thread_id TEXT PRIMARY KEY,project_id TEXT,title TEXT,updated_at TEXT)"
    )
    db.execute("INSERT INTO projection_threads VALUES('parent','p','Old title','old')")
    db.commit()
    db.close()
    with provider(root, source_mode=source_mode, thread_id="parent") as p:
        result = p.snapshot()
    assert result.thread_id is None and result.warnings == ["thread_not_found"]


def test_memory_pressure_returns_unavailable_instead_of_crashing(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db)
    db.commit()
    db.close()
    with provider(root) as p:

        def exhausted(path):
            raise MemoryError()

        monkeypatch.setattr(p, "_copy", exhausted)
        result = p.snapshot()
    assert result.context.terms == []
    assert result.warnings == ["snapshot_resource_error"]


def test_one_shot_collection_and_snapshot_destination_guard(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db)
    message(db)
    db.commit()
    db.close()
    bundle = collect_t3_context(
        root, "parent", source_mode="copy", snapshot_dir=tmp_path / "snapshots"
    )
    assert "useAuthState" in {t.text for t in bundle.terms}
    assert list((tmp_path / "snapshots").iterdir()) == []
    with (
        T3ContextProvider(root, source_mode="copy", snapshot_dir=root / "snapshots") as p,
        pytest.raises(ValueError, match="outside T3"),
    ):
        p.snapshot()
    assert not (root / "snapshots").exists()


def test_stalled_chunk_times_out_without_sql_or_stale_context_and_recovers(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    source, db = database(root)
    thread(db)
    message(db)
    db.commit()
    db.close()
    with provider(root, snapshot_timeout=1.0) as p:
        assert p.snapshot().thread_id == "parent"
        # Force a multi-chunk recopy of a changed source, not cache reuse.
        with sqlite3.connect(source) as db:
            db.execute("CREATE TABLE unused(data BLOB)")
            db.execute("INSERT INTO unused VALUES(zeroblob(3145728))")
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        clock = [0.0]
        original_open = Path.open
        reads = []

        class SlowRead:
            def __init__(self, stream):
                self.stream = stream

            def __enter__(self):
                self.stream.__enter__()
                return self

            def __exit__(self, *args):
                return self.stream.__exit__(*args)

            def read(self, size):
                reads.append(size)
                clock[0] += 0.6
                return self.stream.read(size)

        def slow_open(path, *args, **kwargs):
            stream = original_open(path, *args, **kwargs)
            return SlowRead(stream) if path == source and args == ("rb",) else stream

        def forbid_sql(*args, **kwargs):
            pytest.fail("interrupted copy must not open SQLite")

        with monkeypatch.context() as patch:
            patch.setattr(t3, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
            patch.setattr(Path, "open", slow_open)
            patch.setattr(t3.sqlite3, "connect", forbid_sql)
            result = p.snapshot()
        assert result.warnings == ["snapshot_timeout"]
        assert result.selection == "unavailable" and result.messages == []
        assert result.context.terms == [] and result.revision == ""
        assert not result.cache_hit and p._base is None
        assert reads == [1048576, 1048576]
        assert result.timings["copy_ms"] == result.timings["total_ms"] == 1200.0
        assert before == hashlib.sha256(source.read_bytes()).hexdigest()
        # An interrupted partial base cannot be reused as a valid snapshot.
        recovered = p.snapshot()
        assert recovered.thread_id == "parent" and not recovered.cache_hit


def test_retry_budget_is_global_not_reset_per_copy(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db)
    db.commit()
    db.close()
    clock = [0.0]
    original = t3._signature
    calls = []

    def churn(path):
        calls.append(path)
        clock[0] += 0.4
        sig = original(path)
        return (*sig[:-1], len(calls))

    monkeypatch.setattr(t3, "time", SimpleNamespace(perf_counter=lambda: clock[0]))
    monkeypatch.setattr(t3, "_signature", churn)
    with provider(root, copy_attempts=100, snapshot_timeout=1.0) as p:
        result = p.snapshot()
    assert len(calls) == 3  # second attempt stops before its copy
    assert result.warnings == ["snapshot_timeout"]
    assert result.context.terms == []
    assert result.timings["total_ms"] == 1200.0


def test_close_signals_before_lock_and_drains_copy_and_queued_snapshot(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    source, db = database(root)
    thread(db)
    db.commit()
    db.close()
    before = (source.stat().st_mtime_ns, hashlib.sha256(source.read_bytes()).hexdigest())
    entered, release = threading.Event(), threading.Event()
    original = t3._copy_prefix

    def blocked_copy(source, target, size, *, check):
        entered.set()
        assert release.wait(2)
        original(source, target, size, check=check)

    def forbid_sql(*args, **kwargs):
        pytest.fail("cancelled copy must not open SQLite")

    monkeypatch.setattr(t3, "_copy_prefix", blocked_copy)
    monkeypatch.setattr(t3.sqlite3, "connect", forbid_sql)
    p = provider(root, snapshot_timeout=None)
    results = []
    worker = threading.Thread(target=lambda: results.append(p.snapshot()))
    queued = threading.Thread(target=lambda: results.append(p.snapshot()))
    closer = threading.Thread(target=p.close)
    try:
        worker.start()
        assert entered.wait(2)
        directory = Path(p._temp.name)
        queued.start()
        closer.start()
        assert p._closed.wait(1), "close must signal while snapshot owns the lock"
    finally:
        release.set()
        for task in (worker, queued, closer):
            if task.ident is not None:
                task.join(2)
        p.close()
    assert not any(task.is_alive() for task in (worker, queued, closer))
    assert len(results) == 2
    assert all(result.warnings == ["snapshot_cancelled"] for result in results)
    assert not directory.exists() and p._temp is None
    assert p.snapshot().warnings == ["snapshot_cancelled"]
    p.close()  # idempotent
    assert before == (source.stat().st_mtime_ns, hashlib.sha256(source.read_bytes()).hexdigest())


@pytest.mark.parametrize("source_mode", ["copy", "readonly"])
@pytest.mark.parametrize("stop", ["timeout", "cancel"])
def test_sql_progress_interrupts_costly_query(tmp_path, monkeypatch, stop, source_mode):
    root = tmp_path / "t3"
    source, db = database(root)
    thread(db)
    db.commit()
    db.close()
    before = (source.stat().st_mtime_ns, hashlib.sha256(source.read_bytes()).hexdigest())
    cancelled = threading.Event()
    original = sqlite3.connect
    connections, progress_calls = [], []

    class CheckedConnection(sqlite3.Connection):
        def set_progress_handler(self, callback, instructions):
            assert instructions == 1000

            def progress():
                progress_calls.append(True)
                if stop == "cancel":
                    cancelled.set()
                return callback()

            super().set_progress_handler(progress, instructions)

    def guard(path, *args, **kwargs):
        assert "mode=ro" in str(path) and "immutable" not in str(path)
        assert ("snapshots" in str(path)) == (source_mode == "copy")
        connections.append(path)
        return original(path, *args, factory=CheckedConnection, **kwargs)

    def expensive_read(db):
        assert db.execute("PRAGMA query_only").fetchone()[0] == 1
        db.execute(
            "WITH RECURSIVE counter(x) AS (VALUES(0) UNION ALL "
            "SELECT x+1 FROM counter WHERE x<100000000) SELECT sum(x) FROM counter"
        ).fetchone()
        pytest.fail("query must be interrupted")

    monkeypatch.setattr(t3.sqlite3, "connect", guard)
    with provider(
        root, source_mode=source_mode, snapshot_timeout=0.1 if stop == "timeout" else None
    ) as p:
        monkeypatch.setattr(p, "_read", expensive_read)
        started = time.perf_counter()
        result = p.snapshot(cancel_event=cancelled)
        assert time.perf_counter() - started < 2.0
        assert result.warnings == [
            "snapshot_timeout" if stop == "timeout" else "snapshot_cancelled"
        ]
        assert result.context.terms == [] and result.messages == []
        assert connections and progress_calls
        if stop == "cancel":
            assert p.snapshot(cancel_event=cancelled).warnings == ["snapshot_cancelled"]
            cancelled.clear()
        monkeypatch.undo()
        p.snapshot_timeout = 25.0
        assert p.snapshot().thread_id == "parent"
    assert before == (source.stat().st_mtime_ns, hashlib.sha256(source.read_bytes()).hexdigest())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_messages": -1},
        {"max_files": True},
        {"copy_attempts": 0},
        {"thread_id": ""},
        {"source_mode": "immutable"},
        {"source_mode": None},
    ]
    + [{"busy_timeout_ms": value} for value in (-1, True, 51, 1.5, "25")]
    + [{"snapshot_timeout": value} for value in (True, 0, -1, float("nan"), float("inf"), "25")],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        T3ContextProvider(**kwargs)


@pytest.mark.parametrize("v2", [True, False])
def test_default_readonly_is_indexed_bounded_and_never_copies(tmp_path, monkeypatch, v2):
    root = tmp_path / "t3 # %"
    source, writer = database(root, v2=v2, wal=True)
    thread(writer, v2=v2, worktreePath=r"C:\repo-wt")
    for i in range(30):
        message(writer, str(i), text=f"SafeTerm{i}", created=f"2026-10-13T14:{i:02}:00Z", v2=v2)
    if v2:
        writer.execute(
            "INSERT INTO orchestration_v2_projection_turn_items VALUES(?,?,?,?)",
            ("parent", "file_change", 1, json.dumps({"fileName": "src/SafeTerm.py"})),
        )
    writer.commit()
    files = [source, Path(str(source) + "-wal")]
    before = [(p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
    original = sqlite3.connect
    statements, connections = [], []

    def guarded(path, *args, **kwargs):
        assert str(path) == source.resolve().as_uri() + "?mode=ro"
        assert kwargs["uri"] is True and kwargs["timeout"] == 0.025
        assert "immutable" not in str(path)
        db = original(path, *args, **kwargs)
        db.set_trace_callback(statements.append)
        connections.append(db)
        return db

    monkeypatch.setattr(t3.sqlite3, "connect", guarded)
    with T3ContextProvider(root, "parent", snapshot_dir=root / "unused") as p:
        monkeypatch.setattr(p, "_copy", lambda _: pytest.fail("readonly must never copy"))
        result = p.snapshot()
        unchanged = p.snapshot()
        assert unchanged.revision == result.revision and not unchanged.cache_hit
        assert p.source_mode == "readonly" and p.snapshot_timeout == 2.0
        assert p._temp is None and not (root / "unused").exists()
    assert result.selection == "explicit_thread" and result.thread_id == "parent"
    assert len(result.messages) == 20 and result.messages[-1].message_id == "29"
    assert result.cache_status == "readonly" and not result.cache_hit
    assert result.timings["copy_ms"] == 0
    if v2:
        assert result.touched_files == ["src/SafeTerm.py"]
    assert statements and all(sql.split()[0] in ("SELECT", "PRAGMA", "BEGIN") for sql in statements)
    assert "PRAGMA query_only=ON" in statements and "PRAGMA busy_timeout=25" in statements
    assert before == [
        (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files
    ]
    with pytest.raises(sqlite3.ProgrammingError):
        connections[0].execute("SELECT 1")
    writer.close()


def test_readonly_authorizer_rejects_writes_settings_and_private_tables(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    source, writer = database(root)
    thread(writer)
    writer.execute("CREATE TABLE auth_credentials(secret TEXT)")
    writer.commit()
    writer.close()
    before = (source.stat().st_mtime_ns, hashlib.sha256(source.read_bytes()).hexdigest())
    with T3ContextProvider(root, "parent") as p:
        original = p._read

        def checked(db):
            assert db.execute("PRAGMA query_only").fetchone()[0] == 1
            assert db.execute("PRAGMA busy_timeout").fetchone()[0] == 25
            for sql in (
                "UPDATE projection_projects SET workspace_root='changed'",
                "INSERT INTO projection_projects VALUES('new','changed')",
                "CREATE TABLE forbidden(x)",
                "DROP TABLE projection_projects",
                "PRAGMA query_only=OFF",
                "PRAGMA journal_mode=WAL",
                "PRAGMA wal_checkpoint(TRUNCATE)",
                "PRAGMA user_version=9",
                "SELECT secret FROM auth_credentials",
                "ATTACH ':memory:' AS other",
            ):
                with pytest.raises(sqlite3.DatabaseError):
                    db.execute(sql)
            return original(db)

        monkeypatch.setattr(p, "_read", checked)
        assert p.snapshot().thread_id == "parent"
    assert before == (source.stat().st_mtime_ns, hashlib.sha256(source.read_bytes()).hexdigest())


def test_readonly_missing_thread_index_fails_empty_without_scanning(tmp_path):
    root = tmp_path / "t3"
    _, writer = database(root)
    thread(writer)
    message(writer)
    writer.execute("DROP INDEX messages_thread")
    writer.commit()
    writer.close()
    with T3ContextProvider(root, "parent") as p:
        result = p.snapshot()
    assert result.selection == "unavailable" and not result.messages
    assert result.warnings == ["database_unreadable"]


def test_readonly_busy_source_returns_prompt_empty_failure(tmp_path):
    root = tmp_path / "t3"
    _, writer = database(root)
    thread(writer)
    writer.commit()
    writer.execute("BEGIN EXCLUSIVE")  # TEMP rollback-journal fixture only.
    try:
        with T3ContextProvider(root, "parent") as p:
            started = time.perf_counter()
            result = p.snapshot()
            assert time.perf_counter() - started < 1.0
        assert result.warnings == ["snapshot_busy"] and not result.messages
    finally:
        writer.rollback()
        writer.close()


def test_live_readonly_wal_reader_does_not_block_writer_and_refreshes(tmp_path, monkeypatch):
    # All writes target this TEMP D: fixture, never original T3 state.
    root = tmp_path / "t3"
    source, setup = database(root, wal=True)
    thread(setup)
    message(setup, "old1")
    message(setup, "old2", created="2026-10-13T14:01:00Z")
    setup.commit()
    failures, elapsed = [], []
    with T3ContextProvider(root, "parent") as p:
        original = p._read

        def held_reader(db):
            assert db.in_transaction
            cursor = db.execute(
                "SELECT message_id FROM orchestration_v2_projection_messages "
                "WHERE thread_id=? ORDER BY created_at LIMIT 20",
                ("parent",),
            )
            assert cursor.fetchone()[0] == "old1"  # Cursor and transaction both remain open.

            def write():
                started = time.perf_counter()
                try:
                    writer = sqlite3.connect(source, timeout=0)
                    try:
                        message(writer, "new", text="FreshWalTerm", created="2026-10-13T14:02:00Z")
                        writer.commit()
                    finally:
                        writer.close()
                except sqlite3.Error as error:
                    failures.append(type(error).__name__)
                elapsed.append(time.perf_counter() - started)

            worker = threading.Thread(target=write)
            worker.start()
            worker.join(1.0)
            assert not worker.is_alive() and not failures
            assert elapsed[0] < 0.5  # Commit finishes while this reader is held open.
            assert cursor.fetchone()[0] == "old2"
            result = original(db)
            cursor.close()
            return result

        monkeypatch.setattr(p, "_read", held_reader)
        first = p.snapshot()
        assert [m.message_id for m in first.messages] == ["old1", "old2"]
        monkeypatch.setattr(p, "_read", original)
        second = p.snapshot()
        assert second.messages[-1].message_id == "new"
        assert first.revision != second.revision
        assert second.cache_status == "readonly" and p._temp is None
    setup.close()


def test_readonly_close_cancels_running_and_queued_queries(tmp_path, monkeypatch):
    root = tmp_path / "t3"
    _, writer = database(root)
    thread(writer)
    writer.commit()
    writer.close()
    entered = threading.Event()
    results = []
    p = T3ContextProvider(root, "parent", snapshot_timeout=None)

    def expensive(db):
        entered.set()
        db.execute(
            "WITH RECURSIVE c(x) AS (VALUES(0) UNION ALL "
            "SELECT x+1 FROM c WHERE x<100000000) SELECT sum(x) FROM c"
        ).fetchone()
        pytest.fail("close should interrupt query")

    monkeypatch.setattr(p, "_read", expensive)
    worker = threading.Thread(target=lambda: results.append(p.snapshot()))
    queued = threading.Thread(target=lambda: results.append(p.snapshot()))
    worker.start()
    assert entered.wait(2)
    queued.start()
    p.close()
    worker.join(2)
    queued.join(2)
    assert not worker.is_alive() and not queued.is_alive()
    assert len(results) == 2
    assert all(r.warnings == ["snapshot_cancelled"] for r in results)
    assert p._temp is None and p.snapshot().warnings == ["snapshot_cancelled"]
