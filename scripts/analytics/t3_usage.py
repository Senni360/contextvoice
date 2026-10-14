#!/usr/bin/env python
r"""Aggregate analytics of how the user actually uses T3 Code.

Answers, for the live-context design:

* threads / projects over time
* human user-message lengths
* messages per thread
* how fast the active thread / project changes (context-cache lifetime)
* distinct tech terms per thread, and overlap between consecutive messages
* share of messages that look dictated vs typed

The T3 store is opened **read-only**, exactly like
``contextvoice.context.t3``: a ``file:...?mode=ro`` URI, ``query_only=ON``, a
short busy timeout, a read-only SQLite authorizer and one short read
transaction. Nothing is written, no ``-shm`` is touched, no private copy is
made and no WAL checkpoint is requested. (For a heavy run you may point
``--db`` at an existing snapshot instead.)

Privacy: this script prints and writes **numbers only**. Message text is used
transiently for lengths and for the shared T3 term extractor; no text, term
string, thread title or path is ever emitted. Per-run detail is written under
``D:/contextvoice-data/analytics/t3usage/`` (never committed).

Run (from the worktree)::

    set PYTHONPATH=<worktree>\src
    D:\contextvoice-data\venv\Scripts\python.exe scripts\analytics\t3_usage.py
"""

from __future__ import annotations

import argparse
import bisect
import json
import sqlite3
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

# The shared, already-reviewed term extractor (no network, no repo scan).
from contextvoice.context.t3_terms import collect_t3_messages

UTC = timezone.utc
DEFAULT_OUT = Path(r"D:\contextvoice-data\analytics\t3usage")
DEFAULT_DICTATION = Path(r"D:\contextvoice-data\user-dictation")

# A message is treated as "possibly dictated from this event" if it was sent
# within this many seconds after a dictation event.
DICTATION_WINDOWS_S = (5, 30, 120, 600)
# Session = maximal run of human messages in one thread with gaps below this.
SESSION_GAP_S = 30 * 60


# --------------------------------------------------------------------- source


def resolve_db(root: Path) -> Path:
    """Mirror ``T3ContextProvider._databases``: prefer v2, then legacy."""
    if root.is_file():
        return root
    directory = root / "userdata" if (root / "userdata").is_dir() else root
    for name in ("statev2.sqlite", "state.sqlite"):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no T3 state database under {directory}")


def open_readonly(
    path: Path, busy_ms: int = 50, *, allow_all_tables: bool = False
) -> sqlite3.Connection:
    """Open ``path`` read-only with the same discipline as the T3 reader.

    ``allow_all_tables`` broadens the authorizer for the small dictation
    databases; ``mode=ro`` and ``query_only=ON`` still forbid every write.
    """
    prefixes = ("orchestration_v2_projection_", "projection_")
    plain = {"sqlite_master", "sqlite_schema"}

    def authorize(action, first, second, database, trigger):  # noqa: ANN001
        if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ and isinstance(first, str):
            if allow_all_tables or first.startswith(prefixes) or first in plain:
                return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_TRANSACTION and first in ("BEGIN", "ROLLBACK"):
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_PRAGMA:
            name = (first or "").lower()
            if name in ("table_info", "index_list", "index_info", "index_xinfo"):
                return sqlite3.SQLITE_OK
            if name == "query_only" and (second is None or str(second).upper() in ("ON", "1")):
                return sqlite3.SQLITE_OK
            if name == "busy_timeout":
                return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    db = sqlite3.connect(
        path.as_uri() + "?mode=ro", uri=True, timeout=busy_ms / 1000
    )
    try:
        db.row_factory = sqlite3.Row
        db.set_authorizer(authorize)
        db.execute("PRAGMA query_only=ON")
        db.execute(f"PRAGMA busy_timeout={busy_ms}")
        return db
    except BaseException:
        db.close()
        raise


def table_names(db: sqlite3.Connection) -> set[str]:
    return {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def has_columns(db: sqlite3.Connection, table: str, columns: set[str]) -> bool:
    have = {row[1] for row in db.execute(f"PRAGMA table_info([{table}])")}
    return columns <= have


# ----------------------------------------------------------------- parsing


def parse_iso(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None
    return stamp.astimezone(UTC) if stamp.tzinfo else stamp.replace(tzinfo=UTC)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    index = fraction * (len(ordered) - 1)
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def dist(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": round(statistics.fmean(values), 3),
        "p50": round(percentile(values, 0.5), 3),
        "p90": round(percentile(values, 0.9), 3),
        "p99": round(percentile(values, 0.99), 3),
        "max": round(max(values), 3),
    }


def jaccard(a: set[str], b: set[str]) -> float | None:
    union = a | b
    return len(a & b) / len(union) if union else None


# -------------------------------------------------------------------- schema


@dataclass
class Msg:
    message_id: str
    thread_id: str
    role: str
    created_at: datetime | None
    created_by: str
    creation_source: str
    chars: int


def _json(path: str) -> str:
    return f"CASE WHEN json_valid(payload_json) THEN json_extract(payload_json,'{path}') END"


def fetch_threads(db: sqlite3.Connection) -> list[dict]:
    v2 = "orchestration_v2_projection_threads" in table_names(db)
    if v2:
        table = "orchestration_v2_projection_threads"
        sql = (
            "SELECT thread_id, project_id, created_at, updated_at, "
            f"{_json('$.title')} AS title, "
            f"{_json('$.lastVisitedAt')} AS last_visited_at, "
            f"{_json('$.lineage.relationshipToParent')} AS relationship, "
            f"{_json('$.lineage.parentThreadId')} AS parent_thread_id, "
            f"{_json('$.creationSource')} AS creation_source, "
            f"{_json('$.historyOrigin')} AS history_origin, "
            f"{_json('$.worktreePath')} AS worktree_path, "
            "archived_at, deleted_at "
            f"FROM {table}"
        )
    else:
        table = "projection_threads"
        cols = {row[1] for row in db.execute(f"PRAGMA table_info([{table}])")}
        pick = "worktree_path" if "worktree_path" in cols else "NULL AS worktree_path"
        sql = (
            "SELECT thread_id, project_id, created_at, updated_at, title, "
            "NULL AS last_visited_at, NULL AS relationship, NULL AS parent_thread_id, "
            "NULL AS creation_source, NULL AS history_origin, "
            f"{pick}, archived_at, deleted_at FROM {table}"
        )
    out = []
    for row in db.execute(sql):
        data = dict(row)
        data["is_subagent"] = bool(
            data.get("relationship") == "subagent"
            or data.get("parent_thread_id")
            or str(data.get("thread_id", "")).startswith("thread:delegated-task:")
        )
        out.append(data)
    return out


def fetch_message_meta(db: sqlite3.Connection) -> list[Msg]:
    v2 = "orchestration_v2_projection_messages" in table_names(db)
    if v2:
        sql = (
            "SELECT message_id, thread_id, role, created_at, "
            f"{_json('$.createdBy')} AS created_by, "
            f"{_json('$.creationSource')} AS creation_source, "
            f"length({_json('$.text')}) AS chars "
            "FROM orchestration_v2_projection_messages "
            "WHERE role IN ('user','assistant')"
        )
    else:
        table = "projection_thread_messages"
        sql = (
            "SELECT message_id, thread_id, role, created_at, "
            "'user' AS created_by, 'legacy' AS creation_source, length(text) AS chars "
            f"FROM {table} WHERE role IN ('user','assistant')"
        )
    out = []
    for row in db.execute(sql):
        out.append(
            Msg(
                str(row["message_id"]),
                str(row["thread_id"]),
                str(row["role"]),
                parse_iso(row["created_at"]),
                str(row["created_by"] or ""),
                str(row["creation_source"] or ""),
                int(row["chars"] or 0),
            )
        )
    return out


def fetch_thread_texts(db: sqlite3.Connection, thread_ids: set[str]) -> dict[str, list[tuple]]:
    """Fetch (message_id, role, created_at, text) for the wanted threads."""
    if not thread_ids:
        return {}
    placeholders = ",".join("?" * len(thread_ids))
    v2 = "orchestration_v2_projection_messages" in table_names(db)
    if v2:
        sql = (
            "SELECT thread_id, message_id, role, created_at, "
            f"substr({_json('$.text')},1,64000) AS text "
            "FROM orchestration_v2_projection_messages "
            f"WHERE thread_id IN ({placeholders}) AND role IN ('user','assistant') "
            "ORDER BY thread_id, created_at, message_id"
        )
    else:
        sql = (
            "SELECT thread_id, message_id, role, created_at, substr(text,1,64000) AS text "
            f"FROM projection_thread_messages WHERE thread_id IN ({placeholders}) "
            "AND role IN ('user','assistant') ORDER BY thread_id, created_at, message_id"
        )
    grouped: dict[str, list[tuple]] = defaultdict(list)
    for row in db.execute(sql, tuple(thread_ids)):
        grouped[str(row["thread_id"])].append(
            (str(row["message_id"]), str(row["role"]), row["created_at"], row["text"] or "")
        )
    return grouped


def fetch_projects(db: sqlite3.Connection) -> list[dict]:
    if "projection_projects" not in table_names(db):
        return []
    out = []
    for row in db.execute("SELECT project_id, created_at, updated_at FROM projection_projects"):
        out.append(dict(row))
    return out


# ------------------------------------------------------------- term extraction

_TERM_CACHE: dict[str, set[str]] = {}


def message_terms(message_id: str, role: str, text: str) -> set[str]:
    cached = _TERM_CACHE.get(message_id)
    if cached is not None:
        return cached
    bundle = collect_t3_messages(
        [{"role": role, "text": text, "message_id": message_id}],
        max_messages=1,
        max_message_chars=64000,
        max_total_message_chars=64000,
        max_terms=4096,
    )
    terms = {term.text for term in bundle.terms}
    _TERM_CACHE[message_id] = terms
    return terms


# ------------------------------------------------------------------- dictation


def load_handy_events(history_db: Path) -> list[datetime]:
    if not history_db.is_file():
        return []
    db = open_readonly(history_db, allow_all_tables=True)
    try:
        names = table_names(db)
        if "transcription_history" not in names:
            return []
        out = []
        for (stamp,) in db.execute("SELECT timestamp FROM transcription_history"):
            try:
                out.append(datetime.fromtimestamp(float(stamp), tz=UTC))
            except (TypeError, ValueError, OSError, OverflowError):
                continue
        return sorted(out)
    finally:
        db.close()


def load_spokenly_events(root: Path) -> tuple[list[datetime], int]:
    """Return Spokenly event times and how many pasted into a T3 window."""
    if not root.is_dir():
        return [], 0
    out: list[datetime] = []
    into_t3 = 0
    for path in root.rglob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        raw = data.get("creation_date")
        if isinstance(raw, (int, float)) and raw > 0:
            seconds = raw / 1000.0 if raw > 10**11 else float(raw)
            try:
                out.append(datetime.fromtimestamp(seconds, tz=UTC))
            except (OSError, OverflowError, ValueError):
                continue
        destination = json.dumps(data.get("content", {}), ensure_ascii=False).lower()
        if "t3" in destination and ("t3 code" in destination or "t3-code" in destination):
            into_t3 += 1
    return sorted(out), into_t3


def load_wispr_events(db_path: Path) -> tuple[list[datetime], int]:
    if not db_path.is_file():
        return [], 0
    db = open_readonly(db_path, allow_all_tables=True)
    try:
        names = table_names(db)
        if "History" not in names:
            return [], 0
        rows = db.execute("SELECT timestamp FROM History").fetchall()
        out = []
        for (raw,) in rows:
            stamp = parse_iso(raw) if isinstance(raw, str) else None
            if stamp is None and isinstance(raw, (int, float)):
                seconds = float(raw) / 1000.0 if float(raw) > 10**11 else float(raw)
                stamp = datetime.fromtimestamp(seconds, tz=UTC)
            if stamp is not None:
                out.append(stamp)
        return sorted(out), len(rows)
    finally:
        db.close()


# --------------------------------------------------------------------- report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path.home() / ".t3"), help="T3 home, userdata dir or db file")
    ap.add_argument("--db", default=None, help="explicit state db (overrides --root)")
    ap.add_argument("--dictation", default=str(DEFAULT_DICTATION), help="user-dictation copy dir")
    ap.add_argument("--outdir", default=str(DEFAULT_OUT), help="private output dir (D:)")
    ap.add_argument("--print-terms", action="store_true", help="(disabled) never prints term text")
    args = ap.parse_args(argv)

    db_path = Path(args.db) if args.db else resolve_db(Path(args.root).expanduser())
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    dictation_root = Path(args.dictation)

    db = open_readonly(db_path)
    try:
        db.execute("BEGIN")
        threads = fetch_threads(db)
        messages = fetch_message_meta(db)
        projects = fetch_projects(db)

        human = [m for m in messages if m.role == "user" and m.created_by == "user"]
        human_thread_ids = {m.thread_id for m in human}
        thread_texts = fetch_thread_texts(db, human_thread_ids)
    finally:
        db.close()

    # ---- threads / projects ------------------------------------------------
    top_level = [t for t in threads if not t["is_subagent"]]
    subagents = [t for t in threads if t["is_subagent"]]
    worker_threads = [t for t in top_level if str(t["thread_id"]) in human_thread_ids]

    def week_key(stamp: datetime | None) -> str | None:
        if stamp is None:
            return None
        iso = stamp.isocalendar()
        return f"{iso[0]}-W{iso[1]:02d}"

    def month_key(stamp: datetime | None) -> str | None:
        return None if stamp is None else f"{stamp.year}-{stamp.month:02d}"

    thread_created = {str(t["thread_id"]): parse_iso(t["created_at"]) for t in top_level}
    thread_project = {str(t["thread_id"]): str(t["project_id"] or "") for t in threads}

    per_week: dict[str, dict] = defaultdict(
        lambda: {"new_threads": 0, "human_messages": 0, "projects": set()}
    )
    for t in top_level:
        key = week_key(parse_iso(t["created_at"]))
        if key:
            per_week[key]["new_threads"] += 1
    for m in human:
        key = week_key(m.created_at)
        if key:
            per_week[key]["human_messages"] += 1
            per_week[key]["projects"].add(thread_project.get(m.thread_id, ""))
    per_week_out = [
        {
            "week": key,
            "new_threads": val["new_threads"],
            "human_messages": val["human_messages"],
            "distinct_projects": len([p for p in val["projects"] if p]),
        }
        for key, val in sorted(per_week.items())
    ]

    per_month: dict[str, dict] = defaultdict(lambda: {"new_threads": 0, "human_messages": 0, "projects": set()})
    for t in top_level:
        key = month_key(parse_iso(t["created_at"]))
        if key:
            per_month[key]["new_threads"] += 1
    for m in human:
        key = month_key(m.created_at)
        if key:
            per_month[key]["human_messages"] += 1
            per_month[key]["projects"].add(thread_project.get(m.thread_id, ""))
    per_month_out = [
        {
            "month": key,
            "new_threads": val["new_threads"],
            "human_messages": val["human_messages"],
            "distinct_projects": len([p for p in val["projects"] if p]),
        }
        for key, val in sorted(per_month.items())
    ]

    # ---- user message lengths ---------------------------------------------
    lengths = [m.chars for m in human if m.chars > 0]
    length_stats = dist([float(v) for v in lengths])
    length_stats["zero_length"] = sum(1 for m in human if m.chars == 0)
    # words: approximate from chars for the subset that had text fetched later
    words_stats = None

    # ---- messages per thread ----------------------------------------------
    all_per_thread = Counter(m.thread_id for m in messages)
    human_per_thread = Counter(m.thread_id for m in human)
    mp_threads = [float(all_per_thread[t]) for t in human_thread_ids]
    hp_threads = [float(human_per_thread[t]) for t in human_thread_ids]

    # ---- activity / switching ---------------------------------------------
    ordered = sorted([m for m in human if m.created_at], key=lambda m: m.created_at)
    gaps: list[float] = []
    same_thread_gap: list[float] = []
    same_thread = 0
    same_project = 0
    for a, b in zip(ordered, ordered[1:]):
        delta = (b.created_at - a.created_at).total_seconds()
        gaps.append(delta)
        if b.thread_id == a.thread_id:
            same_thread += 1
            same_thread_gap.append(delta)
        if thread_project.get(b.thread_id) == thread_project.get(a.thread_id):
            same_project += 1
    comparisons = max(len(ordered) - 1, 1)

    # sessions: maximal same-thread runs with gaps < SESSION_GAP_S
    sessions: list[dict] = []
    current: dict | None = None
    for m in ordered:
        start_new = (
            current is None
            or m.thread_id != current["thread_id"]
            or (m.created_at - current["last"]).total_seconds() > SESSION_GAP_S
        )
        if start_new:
            current = {"thread_id": m.thread_id, "start": m.created_at, "last": m.created_at, "n": 1}
            sessions.append(current)
        else:
            current["last"] = m.created_at
            current["n"] += 1
    session_minutes = [
        (s["last"] - s["start"]).total_seconds() / 60.0 for s in sessions if s["n"] > 1
    ]

    active_days = Counter(m.created_at.date().isoformat() for m in ordered)
    per_day_threads: dict[str, set] = defaultdict(set)
    per_day_projects: dict[str, set] = defaultdict(set)
    per_day_switches = Counter()
    for m in ordered:
        day = m.created_at.date().isoformat()
        per_day_threads[day].add(m.thread_id)
        per_day_projects[day].add(thread_project.get(m.thread_id, ""))
    for a, b in zip(ordered, ordered[1:]):
        if a.thread_id != b.thread_id:
            per_day_switches[b.created_at.date().isoformat()] += 1

    # ---- terms -------------------------------------------------------------
    human_ids = {m.message_id for m in human}
    thread_term_union: list[float] = []
    consec_user_jaccard: list[float] = []
    consec_all_jaccard: list[float] = []
    user_term_counts: list[float] = []
    all_term_counts: list[float] = []
    user_zero = 0
    user_identical = 0
    all_zero = 0
    all_identical = 0
    for thread_id, rows in thread_texts.items():
        rows = sorted(rows, key=lambda r: (r[2] or "", r[0]))
        user_sets: list[set[str]] = []
        all_sets: list[set[str]] = []
        for message_id, role, created_at, text in rows:
            terms = message_terms(message_id, role, text)
            all_sets.append(terms)
            all_term_counts.append(float(len(terms)))
            if role == "user" and message_id in human_ids:
                user_sets.append(terms)
                user_term_counts.append(float(len(terms)))
        union_terms: set[str] = set()
        for s in all_sets:
            union_terms |= s
        if rows:
            thread_term_union.append(float(len(union_terms)))
        for a, b in zip(user_sets, user_sets[1:]):
            j = jaccard(a, b)
            if j is not None:
                consec_user_jaccard.append(j)
                user_zero += j == 0.0
                user_identical += j == 1.0
        for a, b in zip(all_sets, all_sets[1:]):
            j = jaccard(a, b)
            if j is not None:
                consec_all_jaccard.append(j)
                all_zero += j == 0.0
                all_identical += j == 1.0

    # approximate word counts for the human messages that had text
    word_lengths = []
    for thread_id, rows in thread_texts.items():
        for message_id, role, created_at, text in rows:
            if role == "user" and message_id in human_ids:
                word_lengths.append(len(text.split()))
    if word_lengths:
        words_stats = dist([float(v) for v in word_lengths])

    # ---- dictation ---------------------------------------------------------
    handy = load_handy_events(dictation_root / "handy" / "history.db")
    spokenly, spokenly_t3 = load_spokenly_events(dictation_root / "spokenly" / "History")
    wispr_events, wispr_rows = load_wispr_events(dictation_root / "wispr" / "flow.sqlite")
    events = sorted(handy + spokenly + wispr_events)
    window_max = max(DICTATION_WINDOWS_S)
    pad = timedelta(seconds=window_max)
    coverage_windows = [
        (src[0], src[-1] + pad) for src in (handy, spokenly, wispr_events) if src
    ]

    def in_coverage(stamp: datetime) -> bool:
        return any(start <= stamp <= end for start, end in coverage_windows)

    deltas: list[float] = []
    within = {w: 0 for w in DICTATION_WINDOWS_S}
    covered = 0
    outside = 0
    likely_dictated_chars: list[float] = []
    likely_typed_chars: list[float] = []
    for m in ordered:
        if not in_coverage(m.created_at):
            outside += 1
            continue
        index = bisect.bisect_right(events, m.created_at) - 1
        if index < 0:
            outside += 1
            continue
        delta = (m.created_at - events[index]).total_seconds()
        covered += 1
        if delta <= window_max:
            deltas.append(delta)
        (likely_dictated_chars if delta <= 120 else likely_typed_chars).append(float(m.chars))
        for w in DICTATION_WINDOWS_S:
            if delta <= w:
                within[w] += 1
    dictation = {
        "handy_events": len(handy),
        "spokenly_events": len(spokenly),
        "spokenly_pasted_into_t3": spokenly_t3,
        "wispr_rows": wispr_rows,
        "wispr_events": len(wispr_events),
        "handy_first": handy[0].isoformat() if handy else None,
        "handy_last": handy[-1].isoformat() if handy else None,
        "coverage_windows": [[a.isoformat(), b.isoformat()] for a, b in coverage_windows],
        "covered_human_messages": covered,
        "human_messages_outside_coverage": outside,
        "delta_seconds_within_window": dist(deltas),
        "share_within_seconds": {
            str(w): round(within[w] / covered, 4) if covered else None for w in DICTATION_WINDOWS_S
        },
        "count_within_seconds": {str(w): within[w] for w in DICTATION_WINDOWS_S},
        "chars_likely_dictated_le120s": dist(likely_dictated_chars),
        "chars_likely_typed_gt120s": dist(likely_typed_chars),
    }

    stamp_range = [m.created_at.isoformat() for m in ordered] if ordered else []
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source": {
            "database": db_path.name,
            "file_size": db_path.stat().st_size,
            "mode": "readonly",
            "threads_total": len(threads),
            "top_level_threads": len(top_level),
            "subagent_threads": len(subagents),
            "threads_with_human_messages": len(human_thread_ids),
            "messages_total": len(messages),
            "messages_user_role": sum(1 for m in messages if m.role == "user"),
            "messages_assistant_role": sum(1 for m in messages if m.role == "assistant"),
            "messages_created_by_user": len(human),
        },
        "coverage": {
            "first_human_message": stamp_range[0] if stamp_range else None,
            "last_human_message": stamp_range[-1] if stamp_range else None,
            "first_thread": min((t for t in thread_created.values() if t), default=None),
            "last_thread": max((t for t in thread_created.values() if t), default=None),
        },
        "threads_over_time": {
            "per_week": per_week_out,
            "per_month": per_month_out,
            "by_creation_source": dict(Counter(str(t.get("creation_source") or "none") for t in top_level)),
            "by_history_origin": dict(Counter(str(t.get("history_origin") or "none") for t in top_level)),
        },
        "projects": {
            "total": len(projects),
            "projects_with_human_messages": len({thread_project.get(t) for t in human_thread_ids} - {""}),
        },
        "user_message_length_chars": length_stats,
        "user_message_length_words": words_stats,
        "messages_per_thread": {
            "all_messages": dist(mp_threads),
            "human_messages": dist(hp_threads),
        },
        "activity": {
            "human_messages_timed": len(ordered),
            "active_days": len(active_days),
            "human_messages_per_active_day": dist([float(v) for v in active_days.values()]),
            "distinct_threads_per_active_day": dist([float(len(v)) for v in per_day_threads.values()]),
            "distinct_projects_per_active_day": dist(
                [float(len([p for p in v if p])) for v in per_day_projects.values()]
            ),
            "consecutive_same_thread_share": round(same_thread / comparisons, 4),
            "consecutive_same_project_share": round(same_project / comparisons, 4),
            "gap_seconds": dist(gaps),
            "same_thread_gap_seconds": dist(same_thread_gap),
            "sessions": {
                "count": len(sessions),
                "count_multi_message": sum(1 for s in sessions if s["n"] > 1),
                "messages_per_session": dist([float(s["n"]) for s in sessions]),
                "first_to_last_minutes": dist(session_minutes),
                "sessions_per_active_day": dist(
                    [float(sum(1 for s in sessions if s["start"].date().isoformat() == d))
                     for d in active_days]
                ),
            },
            "thread_switch_events_per_active_day": dist(
                [float(per_day_switches.get(d, 0)) for d in active_days]
            ),
        },
        "terms": {
            "threads_analyzed": len(thread_texts),
            "distinct_terms_per_thread": dist(thread_term_union),
            "terms_per_user_message": dist(user_term_counts),
            "terms_per_any_message": dist(all_term_counts),
            "user_messages_without_terms_share": round(
                sum(1 for v in user_term_counts if v == 0) / max(len(user_term_counts), 1), 4
            ),
            "consecutive_pairs": {
                "user_messages": len(consec_user_jaccard),
                "any_messages": len(consec_all_jaccard),
                "note": "pairs with no terms at all on either side are skipped",
            },
            "consecutive_user_message_jaccard": {
                **dist(consec_user_jaccard),
                "identical_share": round(user_identical / max(len(consec_user_jaccard), 1), 4),
                "zero_overlap_share": round(user_zero / max(len(consec_user_jaccard), 1), 4),
            },
            "consecutive_any_message_jaccard": {
                **dist(consec_all_jaccard),
                "identical_share": round(all_identical / max(len(consec_all_jaccard), 1), 4),
                "zero_overlap_share": round(all_zero / max(len(consec_all_jaccard), 1), 4),
            },
        },
        "dictation": dictation,
    }

    payload = json.dumps(report, indent=2, ensure_ascii=False, default=str)
    (outdir / "metrics.json").write_text(payload, encoding="utf-8")
    print(payload)
    print(f"\n[wrote private detail to {outdir / 'metrics.json'}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
