"""Read-only path proposal; never import config, inspect env files, or run Git.

This is a research helper, not a runtime config change. Only the exact source
marker and Git pointer/commondir metadata are inspected, with bounded reads.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path


def _metadata(path: Path) -> str:
    with path.open("r", encoding="utf-8") as stream:
        value = stream.read(4097)
    if len(value) > 4096 or not value.strip():
        raise ValueError("invalid Git path metadata")
    return value.strip()


def default_repo_main(module_file: Path, cwd: Path) -> Path:
    """Proposed default: exact src layout, standard common .git, else cwd.

    Unrecognised/broken Git metadata falls back to the source checkout. Separate
    Git directories and bare main repositories need an explicit env path.
    """
    module_file = module_file.resolve()
    source = module_file.parent.parent.parent
    if (
        module_file.parent.name != "contextvoice"
        or module_file.parent.parent.name != "src"
        or not (source / "pyproject.toml").is_file()
    ):
        return cwd
    pointer = source / ".git"
    try:
        if pointer.is_file():
            text = _metadata(pointer)
            if not text.startswith("gitdir:") or not text[7:].strip():
                raise ValueError("invalid gitdir pointer")
            git_dir = (source / text[7:].strip()).resolve()
            common = (git_dir / _metadata(git_dir / "commondir")).resolve()
            if (
                common.name == ".git"
                and common.is_dir()
                and (common.parent / "pyproject.toml").is_file()
            ):
                return common.parent
    except (OSError, ValueError):
        pass
    return source


def proposed_env(module_file: Path, cwd: Path, environ: dict[str, str]) -> str | Path:
    # Keep even an empty explicit value verbatim, matching the current contract.
    if "CONTEXTVOICE_ENV" in environ:
        return environ["CONTEXTVOICE_ENV"]
    return default_repo_main(module_file, cwd) / ".env"


def current_literal_root(module_file: Path) -> str | None:
    """Inspect code only; None means the lead has changed the literal default."""
    tree = ast.parse(module_file.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "REPO_MAIN" for target in node.targets
        ):
            call = node.value
            if isinstance(call, ast.Call) and call.args and isinstance(call.args[0], ast.Constant):
                value = call.args[0].value
                return value if isinstance(value, str) else None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--module",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "src/contextvoice/config.py",
    )
    args = parser.parse_args()
    root = current_literal_root(args.module)
    print(
        json.dumps(
            {
                "current_literal_repo_main": root,
                "explicit_env_selected": "CONTEXTVOICE_ENV" in os.environ,
                "proposed_env_path": str(proposed_env(args.module, Path.cwd(), os.environ)),
                "runtime_changed": False,
                "env_files_read": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
