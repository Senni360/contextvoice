"""Explicit Windows uv sync/repair with GPU wheel last; default is read-only audit."""

from __future__ import annotations

import argparse
import json
import ntpath
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ISOLATED_ENV = Path("D:/contextvoice-data/runtime-install-venv")
DEFAULT_CACHE = Path("D:/contextvoice-data/venv-cache")


def read_pins(project: Path) -> str:
    with (project / "pyproject.toml").open("rb") as stream:
        dependencies = tomllib.load(stream)["project"]["dependencies"]
    pins = {}
    for dep in dependencies:
        # An environment marker may follow the pin; this installer targets Windows x64.
        match = re.fullmatch(
            r"(onnxruntime(?:-gpu)?)\s*==\s*(\d+\.\d+\.\d+)\s*(?:;.*)?", dep
        )
        if match:
            if match[1] in pins:
                raise ValueError("Duplicate runtime dependency pin")
            pins[match[1]] = match[2]
        elif re.match(r"onnxruntime(?:-gpu)?(?:\b|\[)", dep):
            raise ValueError("Both runtime dependencies need exact X.Y.Z pins")
    if set(pins) != {"onnxruntime", "onnxruntime-gpu"} or len(set(pins.values())) != 1:
        raise ValueError("CPU and GPU distributions must have matching exact pins")
    return pins["onnxruntime-gpu"]


def require_d_path(path: Path) -> None:
    drive, _ = ntpath.splitdrive(str(path))
    if drive.lower() != "d:" or not ntpath.isabs(str(path)):
        raise ValueError("Environment and uv cache must use absolute D: paths")


def child_environment(prefix: Path, cache: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        UV_CACHE_DIR=str(cache),
        UV_PROJECT_ENVIRONMENT=str(prefix),
        UV_PYTHON_DOWNLOADS="never",
        UV_LINK_MODE="copy",
        PYTHONDONTWRITEBYTECODE="1",
    )
    # The target interpreter and project are explicit; do not inherit another
    # worker's active environment or source tree into verification.
    env.pop("VIRTUAL_ENV", None)
    env.pop("PYTHONPATH", None)
    return env


def run_child(command: list[str], *, env: dict, cwd: Path, capture: bool = False):
    result = subprocess.run(
        command,
        env=env,
        cwd=cwd,
        check=False,
        text=True,
        capture_output=True,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if not capture or result.returncode:
        if result.stdout:
            print(result.stdout, end="", flush=True)
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr, flush=True)
    result.check_returncode()
    return result


def validate_target(python: Path, env: dict, project: Path) -> Path:
    require_d_path(python.resolve())
    result = run_child(
        [
            str(python),
            "-I",
            "-B",
            "-c",
            (
                "import json,sys; print(json.dumps("
                "[sys.prefix,sys.base_prefix,list(sys.version_info[:2])]))"
            ),
        ],
        env=env,
        cwd=project,
        capture=True,
    )
    prefix, base, version = json.loads(result.stdout)
    root = Path(prefix).resolve()
    if root == Path(base).resolve() or version != [3, 12]:
        raise ValueError("Target must be a Python 3.12 virtual environment")
    if python.resolve() != (root / "Scripts" / "python.exe").resolve():
        raise ValueError("Interpreter does not belong to the selected Windows venv")
    require_d_path(root)
    return root


def build_commands(
    uv: str, python: Path, version: str, *, sync: bool, repair: bool, offline: bool
) -> list[list[str]]:
    common = ["--offline"] if offline else []
    commands = []
    if sync:
        commands.append([uv, "sync", "--locked", "--python", str(python), *common])
    if repair or sync:
        for name in ("onnxruntime", "onnxruntime-gpu"):
            commands.append(
                [
                    uv,
                    "--no-config",
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    "--no-deps",
                    "--only-binary",
                    ":all:",
                    "--reinstall-package",
                    name,
                    "--index-url",
                    "https://pypi.org/simple",
                    *common,
                    f"{name}=={version}",
                ]
            )
    return commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python", required=True, type=Path, help="Explicit target venv python.exe"
    )
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--repair", action="store_true", help="Reinstall CPU then GPU, no deps")
    parser.add_argument("--sync", action="store_true", help="Locked full project sync, then repair")
    parser.add_argument("--offline", action="store_true", help="Use only populated uv cache")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print plan; do not install or audit"
    )
    parser.add_argument(
        "--workers-stopped",
        action="store_true",
        help="Operator attests ALL users of the target environment have stopped",
    )
    parser.add_argument("--cpu-smoke", action="store_true", help="Tiny CPU-only Identity inference")
    args = parser.parse_args(argv)
    try:
        project = args.project.resolve()
        version = read_pins(project)
        cache = args.cache.resolve()
        require_d_path(cache)
        python = args.python.resolve()
        env = child_environment(python.parent.parent, cache)
        prefix = validate_target(python, env, project)
        env = child_environment(prefix, cache)
        commands = build_commands(
            args.uv, python, version, sync=args.sync, repair=args.repair, offline=args.offline
        )
        if (
            commands
            and not args.dry_run
            and prefix != ISOLATED_ENV.resolve()
            and not args.workers_stopped
        ):
            raise ValueError(
                "Mutation refused: stop ALL target environment users, then pass "
                "--workers-stopped. Only the dedicated runtime-install-venv is exempt."
            )
        if args.sync and not (project / "uv.lock").is_file():
            raise ValueError("--sync requires an existing uv.lock; ask the lead to update the lock")
        print(
            json.dumps(
                {
                    "version": version,
                    "target": str(prefix),
                    "cache": str(cache),
                    "commands": commands,
                    "dry_run": args.dry_run,
                }
            ),
            flush=True,
        )
        if args.dry_run:
            return 0
        for command in commands:
            run_child(command, env=env, cwd=project)
        # Always import in a new interpreter AFTER install; no loaded DLLs or
        # cached module state can make an overwritten runtime appear healthy.
        verifier = Path(__file__).with_name("runtime_verify.py").resolve()
        command = [str(python), "-I", "-B", str(verifier), "--version", version]
        if args.cpu_smoke:
            command.append("--cpu-smoke")
        run_child(command, env=env, cwd=project)
        return 0
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        print(
            f"Runtime setup failed: {exc}. Repair may be incomplete; audit before use.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
