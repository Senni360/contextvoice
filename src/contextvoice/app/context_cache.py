"""Small process-local context cache with a hard age bound and cheap change signals."""

from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from contextvoice.types import ContextBundle


def _path(value: str | Path | None) -> str | None:
    return str(Path(value).absolute()) if value is not None else None


def _stamp(value: str | Path | None) -> tuple | None:
    if value is None:
        return None
    try:
        stat = Path(value).stat()
        return stat.st_mtime_ns, stat.st_size, stat.st_ino
    except OSError:
        return None


def _repo_signal(repo: str | Path | None) -> tuple:
    if repo is None:
        return ()
    root = Path(repo)
    git = root / ".git"
    # Linked worktrees store their git directory in a small text file.
    if git.is_file():
        try:
            content = git.read_text(encoding="utf-8")[:4096]
            if content.startswith("gitdir: "):
                git = root / content[8:].strip()
        except OSError:
            pass
    head = git / "HEAD"
    ref = None
    try:
        content = head.read_text(encoding="utf-8")[:4096].strip()
        if content.startswith("ref: "):
            ref = git / content[5:]
            common = git / "commondir"
            if common.is_file():
                ref = git / common.read_text(encoding="utf-8").strip() / content[5:]
    except OSError:
        pass
    return tuple(_stamp(p) for p in (root, git, head, git / "index", ref))


class ContextCache:
    """Caller serializes access. Nested unstaged edits expire within ttl_seconds.

    Explicit files and Git HEAD/index changes invalidate immediately. No recursive
    scan runs on a hit. Deep copies prevent a stage or result consumer poisoning
    future clips. Entries remain in memory only and are cleared at shutdown.
    """

    def __init__(self, ttl_seconds: float = 30, max_entries: int = 4, *, clock=time.monotonic):
        if not math.isfinite(ttl_seconds) or ttl_seconds < 0 or max_entries < 1:
            raise ValueError(
                "Context cache requires a finite nonnegative age and positive capacity"
            )
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.clock = clock
        self.entries = OrderedDict()

    def clear(self) -> None:
        self.entries.clear()

    def get(
        self,
        collector: Callable,
        collect: Callable,
        *,
        repo=None,
        markdown=None,
        chat=None,
        refresh=False,
    ) -> tuple[ContextBundle, str]:
        paths = tuple(_path(p) for p in markdown or [])
        key = (collector, _path(repo), paths, _path(chat))
        signal = (_repo_signal(repo), tuple(_stamp(p) for p in paths), _stamp(chat))
        now = self.clock()
        entry = self.entries.get(key)
        if not refresh and entry and now - entry[0] < self.ttl_seconds and signal == entry[1]:
            self.entries.move_to_end(key)
            return copy.deepcopy(entry[2]), "hit"
        # Remove invalid data before collection: a failed refresh cannot revive it.
        self.entries.pop(key, None)
        bundle = collect()
        if not isinstance(bundle, ContextBundle):
            raise TypeError("Context collector must return ContextBundle")
        if self.ttl_seconds:
            self.entries[key] = (now, signal, copy.deepcopy(bundle))
            while len(self.entries) > self.max_entries:
                self.entries.popitem(last=False)
        return bundle, "refresh" if refresh else "miss"
