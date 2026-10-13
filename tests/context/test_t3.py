"""Offline provider checks against small real SQLite/WAL fixtures on D:."""

import hashlib
import json
import sqlite3
from pathlib import Path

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
        """)
    else:
        db.executescript("""
            CREATE TABLE projection_thread_messages(message_id TEXT PRIMARY KEY, thread_id TEXT, role TEXT, created_at TEXT, text TEXT);
            CREATE TABLE projection_turns(thread_id TEXT, requested_at TEXT, checkpoint_files_json TEXT);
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
    return T3ContextProvider(root, snapshot_dir=parent / "snapshots", **kwargs)


def test_v2_paths_messages_touched_files_and_terms(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db, worktreePath=r"C:\repo-wt", title="Improve `AuthProvider`")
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


def test_recent_ignores_workers_children_archived_deleted_and_background_updates(tmp_path):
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
    with provider(root) as p:
        assert p.snapshot().thread_id == "parent"
    with provider(root, thread_id="worker") as p:
        result = p.snapshot()
        assert result.thread_id == "worker" and result.selection == "explicit_thread"
        assert result.is_active is None
    with provider(root, thread_id="missing") as p:
        result = p.snapshot()
        assert result.thread_id is None and result.context.terms == []
        assert "thread_not_found" in result.warnings


def test_unsettled_preferred_but_settled_recent_remains_a_fallback(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db, "settled", updated="2026-10-13T20:00:00Z", settledAt="now")
    thread(db, "unsettled", settledAt="old", settledOverride="unsettled")
    db.commit()
    with provider(root) as p:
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
    with T3ContextProvider(source, snapshot_dir=tmp_path / "snapshots") as p:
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

    def append_after_copy(source, target, size):
        nonlocal appended
        original(source, target, size)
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


def test_explicit_deleted_v2_thread_is_not_resurrected_from_legacy_projection(tmp_path):
    root = tmp_path / "t3"
    _, db = database(root)
    thread(db, deleted_at="now")
    db.execute(
        "CREATE TABLE projection_threads(thread_id TEXT PRIMARY KEY,project_id TEXT,title TEXT,updated_at TEXT)"
    )
    db.execute("INSERT INTO projection_threads VALUES('parent','p','Old title','old')")
    db.commit()
    db.close()
    with provider(root, thread_id="parent") as p:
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
    bundle = collect_t3_context(root, "parent", snapshot_dir=tmp_path / "snapshots")
    assert "useAuthState" in {t.text for t in bundle.terms}
    assert list((tmp_path / "snapshots").iterdir()) == []
    with (
        T3ContextProvider(root, snapshot_dir=root / "snapshots") as p,
        pytest.raises(ValueError, match="outside T3"),
    ):
        p.snapshot()
    assert not (root / "snapshots").exists()


@pytest.mark.parametrize(
    "kwargs", [{"max_messages": -1}, {"max_files": True}, {"copy_attempts": 0}, {"thread_id": ""}]
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        T3ContextProvider(**kwargs)
