"""Private, explicit-review-only correction evidence. Never rewrites text itself."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Mapping

from contextvoice.types import Term

DEFAULT_MEMORY_PATH = Path("D:/contextvoice-data/personal-memory/corrections.sqlite3")
_SOURCES = {"review_panel", "review_pack"}
_ACTIONS = {"accept", "reject", "clear"}
_CONTEXT_KEYS = {"project", "repo", "thread"}


def timestamp(value: str) -> str:
    """Canonical UTC timestamp; naive/local timestamps are not valid evidence."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError
        return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")
    except (ValueError, TypeError, AttributeError):
        raise ValueError("review timestamp must include a timezone") from None


def normalized_heard(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _text(value: str, *, maximum: int = 512) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError("invalid review field")
    return value.strip()


def _context(value: Mapping[str, str] | None) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, Mapping) or set(value) - _CONTEXT_KEYS:
        raise ValueError("unsupported review context selector")
    return {key: _text(val, maximum=2048) for key, val in sorted(value.items())}


@dataclass(frozen=True)
class ReviewAction:
    """One deliberate user decision, not an inferred send/edit difference.

    Reuse review_id for revisions of the SAME reviewed span. Different clips must
    have different review_ids. An event_id is immutable and replay-idempotent.
    The caller must originate this object from an actual review UI action.
    """

    event_id: str
    source: str
    action: str
    heard: str = field(repr=False)
    intended: str = field(repr=False)
    reviewed_at: str
    context: Mapping[str, str] = field(default_factory=dict, repr=False)
    review_id: str | None = None

    def record(self, namespace: str = "panel") -> tuple:
        if self.source not in _SOURCES or self.action not in _ACTIONS:
            raise ValueError("only explicit review actions are accepted")
        if self.action == "clear" and self.review_id is None:
            raise ValueError("clearing a review requires its original review id")
        event_id = _text(self.event_id, maximum=2048)
        return (
            namespace, event_id, _text(self.review_id or event_id, maximum=2048),
            self.source, self.action, _text(self.heard), _text(self.intended),
            timestamp(self.reviewed_at), json.dumps(_context(self.context), sort_keys=True),
        )


@dataclass(frozen=True)
class MemoryMatch:
    heard: str = field(repr=False)
    intended: str = field(repr=False)
    accepts: int
    rejects: int
    last_reviewed_at: str

    @property
    def suppressed(self) -> bool:
        # One active user rejection is enough to withhold this suggestion.
        return self.rejects > 0 or self.accepts == 0


class PersonalMemory:
    """SQLite evidence on D:, transactional writes and read-only query results.

    Suggestions are evidence for T/S/product, never permission to auto-substitute.
    Only matching project/repo/thread scopes and explicit global evidence apply.
    """

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else DEFAULT_MEMORY_PATH
        if os.name == "nt":
            root = Path("D:/contextvoice-data").resolve()
            if not self.path.resolve().is_relative_to(root):
                raise ValueError("personal memory must stay under D:/contextvoice-data")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS actions (
                    namespace TEXT NOT NULL, event_id TEXT NOT NULL,
                    review_id TEXT NOT NULL, source TEXT NOT NULL,
                    action TEXT NOT NULL, heard TEXT NOT NULL, intended TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL, context TEXT NOT NULL,
                    PRIMARY KEY(namespace, event_id)
                );
                CREATE INDEX IF NOT EXISTS review_time ON actions(reviewed_at);
                CREATE TABLE IF NOT EXISTS snapshots (
                    namespace TEXT PRIMARY KEY, revision INTEGER NOT NULL,
                    digest TEXT NOT NULL
                );
            """)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15)
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def _insert(db: sqlite3.Connection, records: list[tuple]) -> int:
        inserted = 0
        for record in records:
            previous = db.execute(
                "SELECT * FROM actions WHERE namespace=? AND event_id=?", record[:2],
            ).fetchone()
            if previous is not None:
                if previous != record:
                    raise ValueError("review event id was reused with changed content")
                continue
            db.execute("INSERT INTO actions VALUES (?,?,?,?,?,?,?,?,?)", record)
            inserted += 1
        return inserted

    def ingest(self, events: Iterable[ReviewAction]) -> dict[str, int]:
        records = [event.record() for event in events]
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            inserted = self._insert(db, records)
        return {"received": len(records), "inserted": inserted, "duplicates": len(records) - inserted}

    def sync_review_pack(
        self, pack_id: str, revision: int, updated_at: str, actions: Iterable[ReviewAction],
    ) -> dict[str, int]:
        """Apply the current R pack snapshot, including clears/draft revocations.

        Historical records stay available for strict earlier/later cutoffs. Older
        snapshots cannot roll back newer reviews. An unchanged snapshot is a no-op.
        """
        namespace = "review_pack:" + _text(pack_id, maximum=1024)
        if type(revision) is not int or revision < 0:
            raise ValueError("invalid review revision")
        now = timestamp(updated_at)
        desired = [a.record(namespace) for a in actions]
        if any(r[3] != "review_pack" for r in desired):
            raise ValueError("review pack contains non-pack evidence")
        if len({r[2] for r in desired}) != len(desired):
            raise ValueError("duplicate review slot")
        digest = hashlib.sha256(json.dumps(sorted(desired)).encode()).hexdigest()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT revision,digest FROM snapshots WHERE namespace=?", (namespace,)).fetchone()
            if previous and (revision < previous[0] or (revision == previous[0] and digest != previous[1])):
                raise ValueError("stale or conflicting review snapshot")
            if previous and revision == previous[0]:
                return {"received": len(desired), "inserted": 0, "cleared": 0}
            rows = db.execute("SELECT rowid,* FROM actions WHERE namespace=? ORDER BY reviewed_at,rowid", (namespace,)).fetchall()
            latest = {r[3]: r[1:] for r in rows}
            records = []
            for record in desired:
                prior = latest.get(record[2])
                # Repeated exports do not add counts or move the evidence date.
                if prior and prior[3:7] == record[3:7] and prior[8] == record[8]:
                    continue
                records.append(record)
            wanted = {r[2] for r in desired}
            clears = 0
            for slot, prior in latest.items():
                if slot not in wanted and prior[4] != "clear":
                    event_id = hashlib.sha256(f"{revision}:clear:{slot}".encode()).hexdigest()
                    records.append((namespace, event_id, slot, "review_pack", "clear", prior[5], prior[6], now, prior[8]))
                    clears += 1
            inserted = self._insert(db, records)
            db.execute("INSERT OR REPLACE INTO snapshots VALUES (?,?,?)", (namespace, revision, digest))
        return {"received": len(desired), "inserted": inserted, "cleared": clears}

    def _matches(self, context: Mapping[str, str] | None, before: str | None) -> list[MemoryMatch]:
        selectors = _context(context)
        cutoff = timestamp(before) if before is not None else None
        with self._connect() as db:
            rows = db.execute(
                "SELECT rowid,* FROM actions " + ("WHERE reviewed_at < ? " if cutoff else "") + "ORDER BY reviewed_at,rowid",
                (cutoff,) if cutoff else (),
            ).fetchall()
        latest = {(r[1], r[3]): r[1:] for r in rows}
        evidence: dict[tuple[str, str], list] = {}
        for row in latest.values():
            _, _, _, _, action, heard, intended, at, raw_scope = row
            scope = json.loads(raw_scope)
            if action == "clear" or any(selectors.get(k) != v for k, v in scope.items()):
                continue
            key = (normalized_heard(heard), intended)
            counts = evidence.setdefault(key, [heard, 0, 0, at])
            counts[1 if action == "accept" else 2] += 1
            counts[3] = max(counts[3], at)
        return [MemoryMatch(vals[0], term, vals[1], vals[2], vals[3]) for (_, term), vals in evidence.items()]

    def lookup(
        self, heard: str, *, context: Mapping[str, str] | None = None,
        before: str | None = None, limit: int = 10, include_suppressed: bool = False,
    ) -> list[MemoryMatch]:
        key = normalized_heard(_text(heard))
        matches = [m for m in self._matches(context, before) if normalized_heard(m.heard) == key and (include_suppressed or not m.suppressed)]
        return sorted(matches, key=lambda m: (-m.accepts, m.intended))[:max(0, limit)]

    def terms(
        self, *, context: Mapping[str, str] | None = None,
        before: str | None = None, limit: int = 64,
    ) -> list[Term]:
        grouped: dict[str, Term] = {}
        for match in sorted(self._matches(context, before), key=lambda m: (-m.accepts, m.intended)):
            if match.suppressed:
                continue
            term = grouped.setdefault(match.intended, Term(
                text=match.intended, spoken_forms=[], weight=1.0,
                source="personal_memory:explicit_review",
            ))
            term.spoken_forms.append(match.heard)
        return list(grouped.values())[:max(0, limit)]

    def stats(self) -> dict[str, int]:
        """Aggregate only; no heard forms, terms, paths or selectors."""
        with self._connect() as db:
            actions = db.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
            packs = db.execute("SELECT COUNT(*) FROM snapshots").fetchone()[0]
        return {"events": actions, "review_packs": packs}
