"""Build and test a wheel and editable source install, borrowing shared deps without sync."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from release_audit_artifact import audit_wheel

DEFAULT_RUN = Path("D:/contextvoice-data/runs/release-audit")
SHARED_PYTHON = Path("D:/contextvoice-data/venv/Scripts/python.exe")
SHARED_SITE = Path("D:/contextvoice-data/venv/Lib/site-packages")


def environment(run: Path, prefix: Path | None = None) -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if not re.search(
            r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIALS?)(?:$|_)", key, re.IGNORECASE
        )
    }
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(key, None)
    env.update(
        UV_CACHE_DIR="D:/contextvoice-data/venv-cache",
        UV_PYTHON_DOWNLOADS="never",
        UV_LINK_MODE="copy",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        TEMP=str(run / "tmp"),
        TMP=str(run / "tmp"),
        CONTEXTVOICE_DATA=str(run / "data"),
        CONTEXTVOICE_ENV=str(run / "empty.env"),
        OPENROUTER_BUDGET_USD="0",
        HF_HOME=str(run / "cache/hf"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_HOME=str(run / "cache/torch"),
        XDG_CACHE_HOME=str(run / "cache"),
        NUMBA_CACHE_DIR=str(run / "cache/numba"),
        TIKTOKEN_CACHE_DIR=str(run / "cache/tokenizer"),
        RUFF_CACHE_DIR=str(run / "cache/ruff"),
    )
    if prefix is not None:
        windows = Path(os.environ.get("SystemRoot", "C:/Windows"))
        env["PATH"] = os.pathsep.join(map(str, (prefix / "Scripts", windows / "System32", windows)))
    return env


def run_command(command: list[str], *, env: dict, cwd: Path) -> subprocess.CompletedProcess:
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    if result.returncode:
        # Commands only use public paths/flags. Do not echo arbitrary subprocess output.
        raise RuntimeError(f"Command failed ({result.returncode}): {command}; stderr suppressed")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument(
        "--allow-no-ui", action="store_true", help="Premerge checks, no asset claim"
    )
    args = parser.parse_args()
    project, run = args.project.resolve(), args.run_dir.resolve()
    if run.drive.lower() != "d:" or not run.is_relative_to(DEFAULT_RUN.resolve()):
        parser.error("Run directory must be under D:/contextvoice-data/runs/release-audit")
    run.mkdir(parents=True, exist_ok=True)
    (run / "tmp").mkdir(exist_ok=True)
    (run / "empty.env").touch()
    env = environment(run)
    from shutil import which

    uv = which("uv")
    if not uv:
        parser.error("uv executable unavailable")
    started = time.perf_counter()
    report = {
        "schema_version": 1,
        "source_commit": run_command(
            ["git", "rev-parse", "HEAD"], env=env, cwd=project
        ).stdout.strip(),
        "offline": True,
        "new_dependencies": [],
        "shared_venv_mutated": False,
    }
    run_command([uv, "lock", "--check", "--offline"], env=env, cwd=project)
    report["lock_check"] = "PASS_OFFLINE"
    run_command(
        [
            uv,
            "build",
            "--wheel",
            "--offline",
            "--python",
            str(SHARED_PYTHON),
            "--out-dir",
            str(run / "wheel"),
        ],
        env=env,
        cwd=project,
    )
    wheels = list((run / "wheel").glob("contextvoice-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("Expected exactly one wheel; use a new run directory")
    report["artifact"] = audit_wheel(wheels[0], project, require_assets=not args.allow_no_ui)
    installations = {}
    for mode in ("wheel", "source"):
        prefix = run / f"{mode}-venv"
        if prefix.exists():
            raise RuntimeError("Use a fresh run directory; existing venvs are never replaced")
        run_command(
            [uv, "venv", "--offline", "--python", str(SHARED_PYTHON), str(prefix)], env=env, cwd=run
        )
        python = prefix / "Scripts/python.exe"
        target = [str(wheels[0])] if mode == "wheel" else ["--editable", str(project)]
        run_command(
            [uv, "pip", "install", "--offline", "--no-deps", "--python", str(python), *target],
            env=env,
            cwd=run,
        )
        site = prefix / "Lib/site-packages"
        # A plain .pth path appends shared deps AFTER the installed package. Do not
        # use site.addsitedir(shared): that would execute its editable checkout .pth.
        (site / "release_audit_borrowed_deps.pth").write_text(
            str(SHARED_SITE) + "\n", encoding="utf-8"
        )
        child_env = environment(run, prefix)
        launcher = prefix / "Scripts/contextvoice.exe"
        help_result = run_command([str(launcher), "--help"], env=child_env, cwd=run)
        assert all(
            name in help_result.stdout for name in ("doctor", "serve", "desktop", "transcribe")
        )
        doctor = json.loads(
            run_command(
                [str(launcher), "doctor", "--json", "--metadata-only"], env=child_env, cwd=run
            ).stdout
        )
        assert doctor["mode"] == "METADATA_ONLY"
        assert doctor["torch"]["status"] == doctor["onnxruntime"]["status"] == "NOT_TESTED"
        dist_path = run_command(
            [
                str(python),
                "-I",
                "-B",
                "-c",
                'import importlib.metadata as m; print(m.distribution("contextvoice")._path)',
            ],
            env=child_env,
            cwd=run,
        ).stdout.strip()
        assert Path(dist_path).resolve().is_relative_to(site.resolve())
        expected = site / "contextvoice" if mode == "wheel" else project
        command = [
            str(python),
            "-I",
            "-B",
            str(project / "scripts/release_audit_probe.py"),
            "--expected-root",
            str(expected),
        ]
        if args.allow_no_ui:
            command.append("--allow-no-ui")
        result = json.loads(run_command(command, env=child_env, cwd=run).stdout)
        if mode == "wheel":
            assert (
                result["console_directory"] is None
                or Path(result["console_directory"]).resolve()
                == (site / "contextvoice/web").resolve()
            )
        local = sorted(path.name for path in site.glob("*.dist-info"))
        assert len(local) == 1 and local[0].startswith("contextvoice-"), local
        installations[mode] = {
            **result,
            "metadata_path": dist_path,
            "cli_help": "PASS",
            "cli_doctor": "PASS",
            "local_distributions": local,
            "borrowed_dependencies": str(SHARED_SITE),
        }
    report["installations"] = installations
    if not args.allow_no_ui:
        assert installations["wheel"]["console_csp"] == installations["source"]["console_csp"]
        assert installations["wheel"]["served_assets"] == installations["source"]["served_assets"]
        report["source_wheel_static_policy_parity"] = "PASS"
    report["elapsed_seconds"] = round(time.perf_counter() - started, 3)
    report["passed"] = True
    (run / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
