"""Offline installer safety tests: no subprocess, sync, installs, or ORT import."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location(
    "runtime_install_helper", SCRIPTS / "runtime_install.py"
)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


@pytest.mark.parametrize(
    "dependencies",
    [
        ["onnxruntime==1.24.4", "onnxruntime-gpu==1.31.0"],
        ["onnxruntime>=1.24.4", "onnxruntime-gpu==1.24.4"],
        ["onnxruntime==1.24.4"],
        ["onnxruntime==1.24.4", "onnxruntime==1.24.4", "onnxruntime-gpu==1.24.4"],
    ],
)
def test_refuse_ambiguous_or_mismatched_pins(tmp_path, dependencies):
    (tmp_path / "pyproject.toml").write_text(f"[project]\ndependencies={dependencies!r}\n")
    with pytest.raises(ValueError):
        installer.read_pins(tmp_path)


def test_exact_pins(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\ndependencies=["numpy<2.3", "onnxruntime==1.24.4", "onnxruntime-gpu==1.24.4"]\n'
    )
    assert installer.read_pins(tmp_path) == "1.24.4"


@pytest.mark.parametrize("path", ["C:/cache", "D:relative", "//server/share/cache"])
def test_cache_and_environment_must_be_absolute_d_paths(path):
    with pytest.raises(ValueError):
        installer.require_d_path(Path(path))


def test_command_order_pins_and_quoting():
    python = Path("D:/path with spaces/venv/Scripts/python.exe")
    commands = installer.build_commands(
        "uv", python, "1.24.4", sync=True, repair=False, offline=True
    )
    assert commands[0][:3] == ["uv", "sync", "--locked"]
    assert commands[1][-1] == "onnxruntime==1.24.4"
    assert commands[2][-1] == "onnxruntime-gpu==1.24.4"
    assert all(str(python) in c and "--offline" in c for c in commands)
    assert all("--no-deps" in c and "--reinstall-package" in c for c in commands[1:])
    assert (
        installer.build_commands("uv", python, "1.24.4", sync=False, repair=False, offline=False)
        == []
    )


def setup_cli(monkeypatch, tmp_path):
    (tmp_path / "uv.lock").write_text("# fixture")
    monkeypatch.setattr(installer, "read_pins", lambda _: "1.24.4")
    monkeypatch.setattr(installer, "validate_target", lambda *_: Path("D:/shared venv"))
    calls = []
    monkeypatch.setattr(installer, "run_child", lambda command, **kw: calls.append((command, kw)))
    args = ["--project", str(tmp_path), "--python", "D:/shared venv/Scripts/python.exe"]
    return args, calls


def test_default_only_verifies_in_fresh_isolated_interpreter(monkeypatch, tmp_path):
    args, calls = setup_cli(monkeypatch, tmp_path)
    assert installer.main(args) == 0
    assert len(calls) == 1
    assert calls[0][0][1:3] == ["-I", "-B"]
    assert "runtime_verify.py" in calls[0][0][3]


@pytest.mark.parametrize("action", ["--repair", "--sync"])
def test_refuses_shared_mutation_without_stopped_workers(monkeypatch, tmp_path, action):
    args, calls = setup_cli(monkeypatch, tmp_path)
    assert installer.main([*args, action]) == 1
    assert calls == []


def test_dry_run_is_safe_without_worker_attestation(monkeypatch, tmp_path):
    args, calls = setup_cli(monkeypatch, tmp_path)
    assert installer.main([*args, "--sync", "--dry-run"]) == 0
    assert calls == []


def test_sync_then_repair_then_verify(monkeypatch, tmp_path):
    args, calls = setup_cli(monkeypatch, tmp_path)
    assert installer.main([*args, "--sync", "--workers-stopped", "--cpu-smoke"]) == 0
    assert len(calls) == 4
    assert calls[0][0][1] == "sync"
    assert calls[1][0][-1] == "onnxruntime==1.24.4"
    assert calls[2][0][-1] == "onnxruntime-gpu==1.24.4"
    assert calls[3][0][-1] == "--cpu-smoke"
    assert all(
        call[1]["env"]["UV_PROJECT_ENVIRONMENT"] == str(Path("D:/shared venv")) for call in calls
    )


def test_sync_failure_stops_before_reinstall_or_smoke(monkeypatch, tmp_path):
    args, calls = setup_cli(monkeypatch, tmp_path)

    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(installer, "run_child", fail)
    assert installer.main([*args, "--sync", "--workers-stopped"]) == 1
    assert len(calls) == 1


def test_no_inherited_active_environment_or_pythonpath(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "C:/another worker/venv")
    monkeypatch.setenv("PYTHONPATH", "C:/another worker/src")
    env = installer.child_environment(Path("D:/target"), Path("D:/cache"))
    assert "VIRTUAL_ENV" not in env and "PYTHONPATH" not in env
    assert env["UV_CACHE_DIR"] == str(Path("D:/cache"))
    assert env["UV_LINK_MODE"] == "copy"
    assert env["UV_PYTHON_DOWNLOADS"] == "never"


def test_windows_children_hidden_with_piped_output(monkeypatch, tmp_path):
    observed = {}

    def run(command, **kwargs):
        observed.update(kwargs)
        return subprocess.CompletedProcess(command, 0, "ok\n", "")

    monkeypatch.setattr(installer.subprocess, "run", run)
    installer.run_child(["fake uv"], env={}, cwd=tmp_path)
    assert observed["capture_output"] is True
    assert "shell" not in observed
    assert observed["creationflags"] == (
        subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    )


@pytest.mark.parametrize(
    "prefix,base,version",
    [
        ("D:/system", "D:/system", [3, 12]),
        ("D:/target", "C:/base", [3, 13]),
        ("D:/different", "C:/base", [3, 12]),
    ],
)
def test_rejects_system_wrong_python_and_wrong_target(monkeypatch, tmp_path, prefix, base, version):
    import json

    monkeypatch.setattr(
        installer,
        "run_child",
        lambda *a, **kw: SimpleNamespace(stdout=json.dumps([prefix, base, version])),
    )
    with pytest.raises(ValueError):
        installer.validate_target(Path("D:/target/Scripts/python.exe"), {}, tmp_path)
