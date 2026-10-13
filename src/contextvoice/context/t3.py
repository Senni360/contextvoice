"""Bounded T3 context from live read-only SQLite or explicit private file copies.

The desktop's selected composer is not persisted in the observed T3 schema.
Without an explicit thread ID, selection is an *inferred* recent top-level thread.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal, Self

from contextvoice.context.collector import (
    CollectOptions,
    _clean,
    _secret_path,
    collect,
    spoken_forms,
)
from contextvoice.types import ContextBundle, Term

__all__ = ["T3ContextProvider", "T3Message", "T3ThreadSnapshot", "collect_t3_context"]

_V2 = "orchestration_v2_projection_"
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [^-]*PRIVATE KEY-----[\s\S]*?(?:-----END [^-]*PRIVATE KEY-----|$)"
)
_CREDENTIAL_NAME = re.compile(
    r"(?i)(?<![\w-])(?:[\w-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|"
    r"password|passwd|client[_-]?secret|private[_-]?key|secret[_-]?key|token|secret))"
    r"(?=[\"']?\s*[:=])"
)
_AUTH_HEADER = re.compile(
    r"(?im)\b(?:authorization|proxy-authorization|cookie|set-cookie)\s*:[^\r\n]*"
)
_SECRET_TOKEN = re.compile(
    r"\b(?:github_pat_[\w]+|glpat-[\w-]+|xox[baprs]-[\w-]+|"
    r"eyJ[\w-]+\.[\w-]+\.[\w-]+)\b"
)
_URL_AUTH = re.compile(r"(https?://)[^\s/@:]+:[^\s/@]+@", re.IGNORECASE)


def _sanitize(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = _PRIVATE_KEY.sub("", text)
    text = _AUTH_HEADER.sub("", text)
    # Normalize prefixed environment names so the existing span redactor also
    # covers OPENROUTER_API_KEY and nested/unterminated credential values.
    text = _CREDENTIAL_NAME.sub("secret", text)
    text = _clean(text)
    text = _SECRET_TOKEN.sub("", text)
    return _URL_AUTH.sub(r"\1[redacted]@", text).replace("\x00", "")


@dataclass(frozen=True)
class T3Message:
    role: str
    text: str = field(repr=False)
    created_at: str = ""
    message_id: str = ""


@dataclass
class T3ThreadSnapshot:
    thread_id: str | None = None
    project_path: str | None = None
    messages: list[T3Message] = field(default_factory=list, repr=False)
    touched_files: list[str] = field(default_factory=list)
    context: ContextBundle = field(default_factory=ContextBundle, repr=False)
    selection: Literal["explicit_thread", "inferred_recent", "unavailable"] = "unavailable"
    # Neither a caller-supplied ID, lastVisitedAt nor activeRunId proves UI focus.
    is_active: bool | None = None
    worktree_path: str | None = None
    workspace_root: str | None = None
    title: str = field(default="", repr=False)
    updated_at: str = ""
    warnings: list[str] = field(default_factory=list)
    revision: str = ""
    cache_hit: bool = False
    cache_status: str = "unavailable"
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def version(self) -> str:
        return self.revision


class _CopyChanged(OSError):
    pass


class _SnapshotStopped(Exception):
    def __init__(self, code: str) -> None:
        self.code = code


class _SnapshotBudget:
    def __init__(
        self,
        started: float,
        timeout: float | None,
        closed: threading.Event,
        cancelled: threading.Event | None,
    ) -> None:
        self.deadline = None if timeout is None else started + timeout
        self.closed = closed
        self.cancelled = cancelled

    def check(self) -> None:
        if self.closed.is_set() or (self.cancelled is not None and self.cancelled.is_set()):
            raise _SnapshotStopped("snapshot_cancelled")
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise _SnapshotStopped("snapshot_timeout")

    def progress(self) -> int:
        # SQLite callbacks must return interruption, not raise an exception that
        # sqlite3 would replace with an opaque OperationalError.
        try:
            self.check()
        except _SnapshotStopped:
            return 1
        return 0


def _signature(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _copy_prefix(
    source: Path,
    target: Path,
    size: int,
    *,
    check: Callable[[], None],
) -> None:
    # Ordinary read handles only. In particular, do not use sqlite3.backup on
    # the source, copy its -shm file or obtain SQLite locks there.
    check()
    with source.open("rb") as src, target.open("wb") as dst:
        remaining = size
        while remaining:
            check()
            block = src.read(min(1024 * 1024, remaining))
            check()
            if not block:
                raise _CopyChanged("short_read")
            dst.write(block)
            remaining -= len(block)
    check()


def _wal_state(path: Path) -> tuple[bytes, int] | None:
    try:
        with path.open("rb") as stream:
            return stream.read(32), os.fstat(stream.fileno()).st_size
    except FileNotFoundError:
        return None


def _columns(db: sqlite3.Connection, table: str) -> set[str]:
    # Table names are constants owned by this module, never caller input.
    return {row[1] for row in db.execute(f"PRAGMA table_info({table})")}


def _json_field(path: str) -> str:
    # Projection rows can be partially migrated/corrupt; one malformed payload
    # should not discard all otherwise usable messages or file metadata.
    return f"CASE WHEN json_valid(payload_json) THEN json_extract(payload_json,'{path}') END"


class T3ContextProvider:
    """Read live SQLite without writes; optionally retain a private DB copy.

    ``root`` accepts ~/.t3, its userdata directory, or a database filename.
    ``source_mode="readonly"`` opens live mode=ro SQLite; ``copy`` explicitly
    retains private base/WAL snapshots. Never use immutable on live state.
    ``busy_timeout_ms`` is 0..50 ms (default 25); ``snapshot_timeout`` defaults
    to two seconds. ``snapshot_dir`` is used only in copy mode and defaults to
    CONTEXTVOICE_DATA/runs/s2-t3/snapshots (D:).
    ``snapshot_timeout`` is one cooperative time budget in seconds per snapshot;
    None disables the deadline. close() permanently cancels pending snapshots.
    Retain the provider across requests; call close() at server shutdown.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        thread_id: str | None = None,
        *,
        snapshot_dir: str | Path | None = None,
        source_mode: Literal["readonly", "copy"] = "readonly",
        busy_timeout_ms: int = 25,
        max_messages: int = 20,
        max_message_chars: int = 4000,
        max_total_message_chars: int = 24000,
        max_files: int = 64,
        max_terms: int = 256,
        copy_attempts: int = 3,
        snapshot_timeout: float | None = 2.0,
    ) -> None:
        for name, value in {
            "max_messages": max_messages,
            "max_message_chars": max_message_chars,
            "max_total_message_chars": max_total_message_chars,
            "max_files": max_files,
            "max_terms": max_terms,
            "copy_attempts": copy_attempts,
            "busy_timeout_ms": busy_timeout_ms,
        }.items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if source_mode not in ("readonly", "copy"):
            raise ValueError("source_mode must be readonly or copy")
        if busy_timeout_ms > 50:
            raise ValueError("busy_timeout_ms must be at most 50")
        if not copy_attempts:
            raise ValueError("copy_attempts must be positive")
        if thread_id is not None and (not isinstance(thread_id, str) or not thread_id.strip()):
            raise ValueError("thread_id must be a nonempty string")
        if snapshot_timeout is not None and (
            isinstance(snapshot_timeout, bool)
            or not isinstance(snapshot_timeout, (int, float))
            or not math.isfinite(snapshot_timeout)
            or snapshot_timeout <= 0
        ):
            raise ValueError("snapshot_timeout must be finite and positive, or None")
        self.root = Path(root).expanduser() if root is not None else Path.home() / ".t3"
        self.thread_id = thread_id
        data = Path(os.environ.get("CONTEXTVOICE_DATA", r"D:\contextvoice-data"))
        self.snapshot_dir = (
            Path(snapshot_dir) if snapshot_dir is not None else data / "runs/s2-t3/snapshots"
        )
        self.max_messages = max_messages
        self.max_message_chars = max_message_chars
        self.max_total_message_chars = max_total_message_chars
        self.max_files = max_files
        self.max_terms = max_terms
        self.source_mode = source_mode
        self.busy_timeout_ms = busy_timeout_ms
        self.copy_attempts = copy_attempts
        self.snapshot_timeout = snapshot_timeout
        self._temp: tempfile.TemporaryDirectory | None = None
        self._base: tuple[Path, tuple] | None = None
        self._copy_reused = False
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._budget: _SnapshotBudget | None = None

    def close(self) -> None:
        """Cancel/drain snapshots and delete private copies; terminal/idempotent.

        Signal before waiting for the lock so an active copy/query can stop.
        """
        self._closed.set()
        with self._lock:
            if self._temp is not None:
                self._temp.cleanup()
            self._temp = None
            self._base = None

    def _check(self) -> None:
        if self._budget is not None:
            self._budget.check()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _databases(self) -> list[Path]:
        if self.root.is_file():
            return [self.root]
        directory = self.root / "userdata" if (self.root / "userdata").is_dir() else self.root
        databases = [
            p for name in ("statev2.sqlite", "state.sqlite") if (p := directory / name).is_file()
        ]
        # The current v2 store must not silently send us into stale legacy data,
        # even when an explicit ID has been deleted from its current projection.
        return databases[:1]

    def _copy(self, source: Path) -> Path:
        self._check()
        source = source.resolve()
        output_root = self.snapshot_dir.resolve()
        # A caller cannot accidentally direct snapshot writes into T3 state.
        protected = [
            self.root.resolve() if self.root.is_dir() else source.parent,
            Path.home() / ".t3",
        ]
        if source.parent.name == "userdata":
            protected.append(source.parent.parent)
        if any(output_root.is_relative_to(p.resolve()) for p in protected):
            raise ValueError("snapshot_dir must be outside T3 state")
        if self._temp is None:
            output_root.mkdir(parents=True, exist_ok=True)
            self._temp = tempfile.TemporaryDirectory(prefix="t3-", dir=output_root)
        target = Path(self._temp.name) / "context.sqlite"
        wal = Path(str(source) + "-wal")
        target_wal = Path(str(target) + "-wal")
        for _ in range(self.copy_attempts):
            self._check()
            before = _signature(source)
            self._copy_reused = self._base == (source, before)
            if not self._copy_reused:
                # Invalidate before writing: a cancelled partial recopy must
                # never be mistaken for the last validated base copy.
                self._base = None
                _copy_prefix(source, target, before[2], check=self._check)
            self._check()
            # SQLite's shared-memory index belongs only to the private copy and
            # must be rebuilt after changing the WAL; never copy source -shm.
            Path(str(target) + "-shm").unlink(missing_ok=True)
            target_wal.unlink(missing_ok=True)
            first = _wal_state(wal)
            try:
                if first is not None and first[1]:
                    _copy_prefix(wal, target_wal, first[1], check=self._check)
                self._check()
                after = _signature(source)
                last = _wal_state(wal)
                # Appending frames is safe. A checkpoint changing the DB, WAL
                # deletion/truncation, or salt/header reset requires retrying.
                stable_wal = (
                    first == last
                    if first is None or last is None
                    else (first[0] == last[0] and last[1] >= first[1])
                )
                copied_header = _wal_state(target_wal)
                self._check()
                valid_header = (
                    first is None
                    or not first[1]
                    or (copied_header is not None and copied_header[0] == first[0])
                )
                if before == after and stable_wal and valid_header:
                    self._base = (source, before)
                    return target
            except FileNotFoundError:
                pass
            self._base = None
        raise _CopyChanged("source_changed_during_copy")

    @staticmethod
    def _authorize(
        action: int,
        first: str | None,
        second: str | None,
        database: str | None,
        trigger: str | None,
    ) -> int:
        # Defense in depth: query_only and mode=ro remain independently enforced.
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and first in {
            "sqlite_master",
            "sqlite_schema",
            "projection_projects",
            "projection_threads",
            "projection_thread_messages",
            "projection_turns",
            _V2 + "threads",
            _V2 + "messages",
            _V2 + "turn_items",
            _V2 + "checkpoints",
        }:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_TRANSACTION and first in ("BEGIN", "ROLLBACK"):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA:
            name = (first or "").lower()
            if name in ("table_info", "index_list", "index_info", "index_xinfo"):
                return sqlite3.SQLITE_OK
            if name == "query_only" and (second is None or second.upper() in ("ON", "1")):
                return sqlite3.SQLITE_OK
            if name == "busy_timeout":
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _connect(self, target: Path) -> sqlite3.Connection:
        # Do not use immutable: it ignores live WAL changes and normal locking.
        db = sqlite3.connect(
            target.as_uri() + "?mode=ro", uri=True, timeout=self.busy_timeout_ms / 1000
        )
        try:
            db.row_factory = sqlite3.Row
            db.set_authorizer(self._authorize)
            db.execute("PRAGMA query_only=ON")
            db.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms}")
            return db
        except BaseException:
            db.close()
            raise

    def _select(self, db: sqlite3.Connection, sql: str, parameters: tuple | list):
        self._check()
        if self.source_mode == "readonly" and parameters:
            plan = db.execute("EXPLAIN QUERY PLAN " + sql, parameters).fetchall()
            # Do not scan a live multi-GB projection if its thread index is absent.
            # The inferred candidate query is intentionally capped to recent metadata;
            # exact thread/project lookups and all associated row queries require SEARCH.
            if not any("SEARCH " in row[3] and " USING " in row[3] for row in plan):
                raise sqlite3.OperationalError("required_context_index_missing")
        self._check()
        return db.execute(sql, parameters)

    def snapshot(self, *, cancel_event: threading.Event | None = None) -> T3ThreadSnapshot:
        """Return sanitized, bounded context, or an empty snapshot with codes.

        Expected unavailable/busy/corrupt source failures do not crash dictation.
        Set cancel_event to stop this call; timeout/cancel return fixed codes.
        Invalid constructor options and unsafe output paths raise ValueError.
        """
        started = time.perf_counter()
        budget = _SnapshotBudget(started, self.snapshot_timeout, self._closed, cancel_event)
        # Queue time counts too. Do not let concurrent callers wait unboundedly
        # behind a copy; close() and caller cancellation are observed here.
        acquired = False
        try:
            while not acquired:
                budget.check()
                wait = 0.05
                if budget.deadline is not None:
                    wait = min(wait, max(0.0, budget.deadline - time.perf_counter()))
                acquired = self._lock.acquire(timeout=wait)
            budget.check()
            self._budget = budget
            return self._snapshot(started)
        except _SnapshotStopped as stopped:
            return self._finish(T3ThreadSnapshot(warnings=[stopped.code]), started, 0.0, 0.0)
        finally:
            if acquired:
                self._budget = None
                self._lock.release()

    def _snapshot(self, started: float) -> T3ThreadSnapshot:
        copy_ms, read_ms = 0.0, 0.0
        warnings: list[str] = []
        sources = self._databases()
        self._check()
        if not sources:
            return self._finish(
                T3ThreadSnapshot(warnings=["database_not_found"]), started, copy_ms, read_ms
            )
        for source in sources:
            try:
                self._check()
                stage = time.perf_counter()
                try:
                    target = self._copy(source) if self.source_mode == "copy" else source.resolve()
                finally:
                    if self.source_mode == "copy":
                        copy_ms += (time.perf_counter() - stage) * 1000
                stage = time.perf_counter()
                try:
                    self._check()
                    db = self._connect(target)
                    try:
                        assert self._budget is not None
                        db.set_progress_handler(self._budget.progress, 1000)
                        db.execute("BEGIN")
                        result = self._read(db)
                        self._check()
                    finally:
                        db.close()
                finally:
                    read_ms += (time.perf_counter() - stage) * 1000
                if result.thread_id is not None:
                    result.warnings = warnings + result.warnings
                    result.cache_hit = self.source_mode == "copy" and self._copy_reused
                    result.cache_status = (
                        "readonly"
                        if self.source_mode == "readonly"
                        else "wal_refresh"
                        if self._copy_reused
                        else "database_copy"
                    )
                    result = self._finish(result, started, copy_ms, read_ms)
                    self._check()
                    return result
                warnings.extend(result.warnings)
            except _SnapshotStopped as stopped:
                warnings = [stopped.code]
                self._base = None
                break
            except _CopyChanged:
                warnings.append("snapshot_busy")
                break
            except sqlite3.Error as error:
                # Never report DB error text, SQL payloads or message bodies.
                try:
                    self._check()
                except _SnapshotStopped as stopped:
                    warnings = [stopped.code]
                else:
                    code = getattr(error, "sqlite_errorcode", 0) or 0
                    warnings.append(
                        "snapshot_busy"
                        if code & 255 in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
                        else "database_unreadable"
                    )
                self._base = None
                break
            except OSError:
                warnings.append("snapshot_io_error")
                self._base = None
                break
            except MemoryError:
                warnings.append("snapshot_resource_error")
                self._base = None
                break
        try:
            self._check()
        except _SnapshotStopped as stopped:
            warnings = [stopped.code]
            self._base = None
        return self._finish(
            T3ThreadSnapshot(warnings=list(dict.fromkeys(warnings))), started, copy_ms, read_ms
        )

    def _finish(
        self, result: T3ThreadSnapshot, started: float, copy_ms: float, read_ms: float
    ) -> T3ThreadSnapshot:
        if result.thread_id is not None:
            content = {
                "thread_id": result.thread_id,
                "project_path": result.project_path,
                "title": result.title,
                "selection": result.selection,
                "messages": [(m.role, m.message_id, m.created_at, m.text) for m in result.messages],
                "files": result.touched_files,
                "terms": [(t.text, t.weight, t.kind) for t in result.context.terms],
            }
            result.revision = hashlib.sha256(
                json.dumps(content, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
        result.timings = {
            "copy_ms": round(copy_ms, 3),
            "read_ms": round(read_ms, 3),
            "total_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        return result

    def _thread(self, db: sqlite3.Connection, v2: bool) -> dict | None:
        table = _V2 + "threads" if v2 else "projection_threads"
        columns = _columns(db, table)
        if not {"thread_id", "project_id", "updated_at"} <= columns:
            return None
        where, parameters = [], []
        if "deleted_at" in columns:
            where.append("deleted_at IS NULL")
        if self.thread_id is not None:
            where.append("thread_id=?")
            parameters.append(self.thread_id)
        else:
            if "archived_at" in columns:
                where.append("archived_at IS NULL")
            if v2:
                where.append(
                    f"COALESCE({_json_field('$.lineage.relationshipToParent')},'') != 'subagent'"
                )
                where.append(f"{_json_field('$.lineage.parentThreadId')} IS NULL")
                where.append(f"{_json_field('$.parentThreadId')} IS NULL")
            where.append("thread_id NOT LIKE 'thread:delegated-task:%'")
        clause = " WHERE " + " AND ".join(where) if where else ""
        fields = ["thread_id", "project_id", "updated_at"]
        fields.append("substr(title,1,4096) AS title" if "title" in columns else "NULL AS title")
        # Thread payloads can contain large unrelated state. Extract bounded
        # selection/path metadata in SQLite instead of materializing SELECT *
        # and decoding the entire JSON document in Python.
        for name, json_name, limit in (
            ("worktree_path", "worktreePath", 2048),
            ("last_visited_at", "lastVisitedAt", 128),
            ("settled_at", "settledAt", 128),
            ("settled_override", "settledOverride", 128),
            ("latest_user_message_at", "latestUserMessageAt", 128),
        ):
            expression = name if name in columns else "NULL"
            if v2:
                expression = f"COALESCE({_json_field('$.' + json_name)},{expression})"
            fields.append(f"substr({expression},1,{limit}) AS {name}")
        # Exact IDs use the primary-key index and fetch only that one row.
        tail = (
            " LIMIT 1"
            if self.thread_id is not None
            else " ORDER BY updated_at DESC,thread_id DESC LIMIT 256"
        )
        rows = self._select(
            db,
            f"SELECT {','.join(fields)} FROM {table}{clause}{tail}",
            parameters,
        )
        candidates = []
        for row in rows:
            self._check()
            data = dict(row)
            if self.thread_id is not None:
                return data
            # settledOverride='unsettled' overrides an old settledAt marker.
            settled = data.get("settled_override") == "settled" or (
                data.get("settled_at") and data.get("settled_override") != "unsettled"
            )
            candidates.append((bool(settled), data))
        if not candidates:
            return None
        # Prefer non-settled threads; if all are settled, use the newest one.
        preferred = [data for settled, data in candidates if not settled] or [
            data for _, data in candidates
        ]
        message_table = _V2 + "messages" if v2 else "projection_thread_messages"
        has_messages = {"thread_id", "role", "created_at"} <= _columns(db, message_table)
        for data in preferred:
            self._check()
            if has_messages:
                row = self._select(
                    db,
                    f"SELECT created_at FROM {message_table} WHERE thread_id=? AND role='user' ORDER BY created_at DESC LIMIT 1",
                    (data["thread_id"],),
                ).fetchone()
                data["latest_user_at"] = row[0] if row else ""
        return max(
            preferred,
            key=lambda data: (
                max(
                    data.get("last_visited_at") or "",
                    data.get("latest_user_at") or "",
                    data.get("latest_user_message_at") or "",
                )
                or data["updated_at"],
                data["updated_at"],
                data["thread_id"],
            ),
        )

    def _read(self, db: sqlite3.Connection) -> T3ThreadSnapshot:
        self._check()
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for v2 in (True, False):
            table = _V2 + "threads" if v2 else "projection_threads"
            if table not in tables:
                continue
            thread = self._thread(db, v2)
            if thread is not None:
                break
            if v2:
                code = "thread_not_found" if self.thread_id is not None else "no_recent_thread"
                return T3ThreadSnapshot(warnings=[code])
        else:
            code = "thread_not_found" if self.thread_id is not None else "no_recent_thread"
            return T3ThreadSnapshot(warnings=[code])
        result = T3ThreadSnapshot(
            thread_id=thread["thread_id"],
            worktree_path=_sanitize(thread.get("worktree_path")) or None,
            title=_sanitize(thread.get("title"))[:300],
            updated_at=thread["updated_at"],
            selection="explicit_thread" if self.thread_id is not None else "inferred_recent",
            warnings=[] if self.thread_id is not None else ["ui_active_thread_unknown"],
        )
        if {"project_id", "workspace_root"} <= _columns(db, "projection_projects"):
            row = self._select(
                db,
                "SELECT substr(workspace_root,1,2048) FROM projection_projects WHERE project_id=?",
                (thread["project_id"],),
            ).fetchone()
            result.workspace_root = _sanitize(row[0]) or None if row else None
        result.project_path = result.worktree_path or result.workspace_root
        self._check()
        result.messages = self._messages(db, result, v2)
        self._check()
        result.touched_files = self._files(db, result, v2)
        self._check()
        result.context = self._context(result)
        self._check()
        return result

    def _messages(
        self, db: sqlite3.Connection, result: T3ThreadSnapshot, v2: bool
    ) -> list[T3Message]:
        table = _V2 + "messages" if v2 else "projection_thread_messages"
        if not self.max_messages or not self.max_message_chars or not self.max_total_message_chars:
            return []
        if not {"thread_id", "message_id", "role", "created_at"} <= _columns(db, table):
            result.warnings.append("messages_unavailable")
            return []
        text = _json_field("$.text") if v2 else "text"
        # Extract only human/assistant text, never provider state, tool outputs,
        # attachments, thinking/reasoning items or arbitrary auth JSON.
        rows = self._select(
            db,
            f"SELECT message_id,role,created_at,substr({text},1,64000) AS text FROM {table} "
            "WHERE thread_id=? AND role IN ('user','assistant') ORDER BY created_at DESC,message_id DESC LIMIT ?",
            (result.thread_id, self.max_messages),
        )
        messages, remaining = [], self.max_total_message_chars
        for row in rows:
            self._check()
            text = _sanitize(row["text"])
            limit = min(self.max_message_chars, remaining)
            if len(text) > limit and "messages_truncated" not in result.warnings:
                result.warnings.append("messages_truncated")
            text = text[:limit]
            if text.strip():
                messages.append(T3Message(row["role"], text, row["created_at"], row["message_id"]))
                remaining -= len(text)
            if remaining <= 0:
                break
        return list(reversed(messages))

    def _files(self, db: sqlite3.Connection, result: T3ThreadSnapshot, v2: bool) -> list[str]:
        if not self.max_files:
            return []
        paths: list[str] = []
        if v2 and {"thread_id", "type", "ordinal", "payload_json"} <= _columns(
            db, _V2 + "turn_items"
        ):
            rows = self._select(
                db,
                f"SELECT substr({_json_field('$.fileName')},1,2048) FROM {_V2}turn_items "
                "WHERE thread_id=? AND type='file_change' ORDER BY ordinal DESC LIMIT ?",
                (result.thread_id, self.max_files * 4),
            )
            paths.extend(row[0] for row in rows if isinstance(row[0], str))
        table = _V2 + "checkpoints" if v2 else "projection_turns"
        columns = _columns(db, table)
        field_name = _json_field("$.files") if v2 else "checkpoint_files_json"
        order = "captured_at" if v2 else "requested_at"
        if {"thread_id", order, "payload_json" if v2 else "checkpoint_files_json"} <= columns:
            for row in self._select(
                db,
                f"SELECT substr({field_name},1,131072) FROM {table} WHERE thread_id=? ORDER BY {order} DESC LIMIT 8",
                (result.thread_id,),
            ):
                self._check()
                try:
                    files = json.loads(row[0]) if isinstance(row[0], str) else []
                except (ValueError, RecursionError):
                    continue
                if isinstance(files, list):
                    paths.extend(
                        item.get("path") if isinstance(item, dict) else item
                        for item in files[: self.max_files * 4]
                    )
        clean = []
        for path in paths:
            self._check()
            if not isinstance(path, str) or not path or len(path) > 2048:
                continue
            path = _sanitize(path).strip()
            if not path or "[redacted]" in path or "://" in path:
                continue
            flavor = (
                PureWindowsPath if "\\" in path or re.match(r"^[A-Za-z]:", path) else PurePosixPath
            )
            parsed = flavor(path)
            if any(_secret_path(Path(part)) for part in parsed.parts) or ".." in parsed.parts:
                continue
            if result.project_path:
                try:
                    path = str(parsed.relative_to(flavor(result.project_path)))
                except ValueError:
                    pass
            path = path.replace("\\", "/")
            if path not in clean:
                clean.append(path)
            if len(clean) >= self.max_files:
                break
        return clean

    def _context(self, result: T3ThreadSnapshot) -> ContextBundle:
        options = CollectOptions(
            max_terms=self.max_terms,
            max_chat_messages=self.max_messages + 1,
            max_snippets=8,
            snippet_chars=500,
            max_total_bytes=256000,
        )
        chat = [{"role": "user", "text": result.title}] + [
            {"role": message.role, "text": message.text} for message in result.messages
        ]
        bundle = collect(chat=chat, options=options)
        for term in bundle.terms:
            term.source = f"t3:{result.thread_id}:{term.source}"
        terms = {term.text: term for term in bundle.terms}
        for path in result.touched_files:
            name = PurePosixPath(path).name
            if name not in terms and len(name) <= 100:
                terms[name] = Term(
                    name, spoken_forms(name), 1.8, "file", f"t3:{result.thread_id}:file_change"
                )
        bundle.terms = sorted(terms.values(), key=lambda term: (-term.weight, term.text))[
            : self.max_terms
        ]
        label = (
            "Explicit T3 thread"
            if result.selection == "explicit_thread"
            else "Inferred recent T3 thread (UI selection unknown)"
        )
        bundle.summary = f"{label}: {result.title}. " + bundle.summary
        return bundle


def collect_t3_context(
    root: str | Path | None = None,
    thread_id: str | None = None,
    **options: object,
) -> ContextBundle:
    """One-shot collection; prepare retained providers in a background worker."""
    with T3ContextProvider(root, thread_id, **options) as provider:
        return provider.snapshot().context
