"""Choose a config default from bounded Git metadata without loading env files.

Only the exact source layout and a standard linked-worktree layout are supported.
No config imports, environment reads, subprocesses, logging or directory searches.
"""

from __future__ import annotations

from pathlib import Path

_METADATA_LIMIT = 4096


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
