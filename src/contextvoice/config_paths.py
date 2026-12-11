"""Choose config defaults without importing config or loading env files.

``default_repo_main`` reads bounded Git metadata; only the exact source layout and a
standard linked-worktree layout are supported. ``default_data_root`` reads only the
mapping it is given. No config imports, subprocesses, logging or directory searches.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

_METADATA_LIMIT = 4096
# Original development layout; still honoured when it already exists.
LEGACY_DATA_ROOT = Path(r"D:\contextvoice-data")


def default_data_root(
    environ: Mapping[str, str] | None = None,
    *,
    platform: str | None = None,
    home: Path | None = None,
    legacy: Path = LEGACY_DATA_ROOT,
) -> Path:
    """Return where models, datasets, caches and runs live.

    Order: ``CONTEXTVOICE_DATA``; an existing legacy ``D:\\contextvoice-data`` on
    Windows; then the per-user data directory (``%LOCALAPPDATA%\\contextvoice``,
    ``~/Library/Application Support/contextvoice`` or ``$XDG_DATA_HOME/contextvoice``).
    """
    environ = os.environ if environ is None else environ
    platform = sys.platform if platform is None else platform
    explicit = environ.get("CONTEXTVOICE_DATA", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    if platform == "win32":
        try:
            if legacy.is_dir():
                return legacy
        except OSError:
            pass
    home = Path.home() if home is None else home
    if platform == "win32":
        base = environ.get("LOCALAPPDATA", "").strip()
        root = Path(base) if base else home / "AppData" / "Local"
    elif platform == "darwin":
        root = home / "Library" / "Application Support"
    else:
        base = environ.get("XDG_DATA_HOME", "").strip()
        root = Path(base) if base else home / ".local" / "share"
    return root / "contextvoice"


def data_root() -> Path:
    """The configured data root, after loading config (and therefore ``.env``)."""
    from contextvoice.config import DATA_ROOT

    return DATA_ROOT


def _metadata(path: Path) -> str:
    # Bound bytes, including invalid UTF-8, rather than decoded characters.
    with path.open("rb") as stream:
        raw = stream.read(_METADATA_LIMIT + 1)
    if len(raw) > _METADATA_LIMIT:
        raise ValueError("oversized Git path metadata")
    value = raw.decode("utf-8").strip()
    if not value or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("invalid Git path metadata")
    return value


def _path_from(base: Path, value: str) -> Path:
    path = Path(value)
    # Windows drive-relative/root-relative paths depend on process drive state.
    if path.anchor and not path.is_absolute():
        raise ValueError("ambiguous Git path metadata")
    return (base / path).resolve()


def default_repo_main(config_file: Path, cwd: Path | None = None) -> Path:
    """Return source/main checkout root, or cwd for an installed wheel.

    The caller appends '.env' and retains explicit CONTEXTVOICE_ENV precedence.
    Malformed, unavailable, cyclic or unconventional Git metadata selects the source
    root instead. An explicit env path is required to share across such worktrees.
    """
    fallback = Path.cwd() if cwd is None else cwd
    try:
        module = config_file.resolve()
    except (OSError, ValueError, RuntimeError):
        return fallback
    if (
        module.name != "config.py"
        or module.parent.name != "contextvoice"
        or module.parent.parent.name != "src"
    ):
        return fallback
    source = module.parent.parent.parent
    try:
        if not (source / "pyproject.toml").is_file():
            return fallback
    except OSError:
        return fallback

    try:
        pointer = source / ".git"
        if not pointer.is_file():  # ordinary .git directory, or source archive
            return source
        text = _metadata(pointer)
        if not text.startswith("gitdir:") or not text[7:].strip():
            return source
        git_dir = _path_from(source, text[7:].strip())
        if not git_dir.is_dir() or git_dir.parent.name != "worktrees":
            return source
        common = _path_from(git_dir, _metadata(git_dir / "commondir"))
        if (
            common.name == ".git"
            and git_dir.parent.parent == common
            and common.is_dir()
            and (common.parent / "pyproject.toml").is_file()
        ):
            return common.parent
    except (OSError, ValueError, RuntimeError):
        pass
    return source
