"""Offline fixtures; no real runtime import, process scan, install, or inference."""

import base64
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "runtime_readiness.py"
spec = importlib.util.spec_from_file_location("readiness", SCRIPT)
readiness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readiness)


def wheel(cache, name, *, broken=False):
    root = cache / "wheels-v6" / "pypi" / name / "1.24.4-cp312-cp312-win_amd64"
    metadata = root / f"{name.replace('-', '_')}-1.24.4.dist-info"
    metadata.mkdir(parents=True)
    (metadata / "METADATA").write_text(f"Name: {name}\nVersion: 1.24.4\n")
    native = root / "onnxruntime" / "capi" / "onnxruntime.dll"
    native.parent.mkdir(parents=True)
    native.write_bytes(b"changed" if broken else b"native fixture")
    digest = (
        base64.urlsafe_b64encode(hashlib.sha256(b"native fixture").digest()).decode().rstrip("=")
    )
    (metadata / "RECORD").write_text(f"onnxruntime/capi/onnxruntime.dll,sha256={digest},14\n")
    return root


def test_empty_markers_are_not_populated_wheels(tmp_path):
    marker = tmp_path / "wheels-v6" / "pypi" / "onnxruntime"
    marker.mkdir(parents=True)
    (marker / "onnxruntime-1.24.4-cp312-cp312-win_amd64.lock").touch()
    (marker / "1.24.4-cp312-cp312-win_amd64.http").write_bytes(b"response")
    assert not readiness.cached_wheels(tmp_path, "1.24.4")["onnxruntime"]["populated"]


@pytest.mark.parametrize("broken", [False, True])
def test_cache_requires_valid_installed_bytes(tmp_path, broken):
    wheel(tmp_path, "onnxruntime", broken=broken)
    wheel(tmp_path, "onnxruntime-gpu")
    report = readiness.cached_wheels(tmp_path, "1.24.4")
    assert report["onnxruntime"]["populated"] is not broken
    assert report["onnxruntime-gpu"]["populated"]


def test_wrong_version_and_non_windows_wheels_do_not_count(tmp_path):
    root = wheel(tmp_path, "onnxruntime")
    root.rename(root.with_name("1.24.4-cp312-cp312-macosx_14_0_arm64"))
    assert not readiness.cached_wheels(tmp_path, "1.24.4")["onnxruntime"]["populated"]
    assert not readiness.cached_wheels(tmp_path, "1.31.0")["onnxruntime"]["populated"]


def test_windows_uv_archive_pointer_and_escape_rejection(tmp_path):
    root = wheel(tmp_path, "onnxruntime")
    archive = tmp_path / "archive-v0" / "fixture"
    archive.parent.mkdir()
    root.rename(archive)
    root.write_text("archive-v0/fixture")
    assert readiness.cached_wheels(tmp_path, "1.24.4")["onnxruntime"]["populated"]
    root.write_text("archive-v0/../../outside")
    assert not readiness.cached_wheels(tmp_path, "1.24.4")["onnxruntime"]["populated"]


def test_powershell_is_not_prefixed_by_an_operator():
    script = readiness.process_script(Path("D:/venv"), 42)
    assert script.startswith("$ErrorActionPreference")
    assert "$observerPid = 42" in script


def test_plan_has_offline_gpu_last_no_dependencies_and_no_sync():
    plan = readiness.planned_commands(
        Path("D:/venv/Scripts/python.exe"), Path("C:/worktree"), Path("D:/cache"), "1.24.4"
    )
    uv = plan["uv_reinstall_plan_only"]
    assert [c[-1] for c in uv] == ["onnxruntime==1.24.4", "onnxruntime-gpu==1.24.4"]
    assert all("--offline" in c and "--no-deps" in c and "sync" not in c for c in uv)
    assert "--workers-stopped" in plan["repair_after_operator_attestation"]
    assert plan["fresh_cpu_probe_after_successful_repair"][1:3] == ["-I", "-B"]
    assert plan["required_child_settings"]["UV_LINK_MODE"] == "copy"


def test_inspection_failure_never_leaks_command_or_attests(monkeypatch, capsys):
    monkeypatch.setattr(readiness.sys, "platform", "win32")
    monkeypatch.setattr(readiness.subprocess, "CREATE_NO_WINDOW", 0, raising=False)

    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["secret command"], stderr="secret environment")

    monkeypatch.setattr(readiness.subprocess, "run", fail)
    assert readiness.inspect_processes(Path("D:/venv")) == {
        "available": False,
        "workers_stopped_attested": False,
    }
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("runtime_passed", [False, True])
def test_audit_executes_only_fresh_verifier_and_never_attests(
    monkeypatch, tmp_path, capsys, runtime_passed
):
    monkeypatch.setattr(readiness.installer, "require_d_path", lambda _: None)
    monkeypatch.setattr(readiness.installer, "read_pins", lambda _: "1.24.4")
    monkeypatch.setattr(readiness.installer, "validate_target", lambda *a: tmp_path / "venv")
    monkeypatch.setattr(
        readiness, "inspect_processes", lambda _: {"workers_stopped_attested": False}
    )
    monkeypatch.setattr(readiness, "cached_wheels", lambda *a: {"cpu": {"populated": True}})
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps({"passed": runtime_passed}), returncode=0)

    monkeypatch.setattr(readiness.subprocess, "run", run)
    assert readiness.main(["--python", str(tmp_path / "venv/Scripts/python.exe")]) == (
        0 if runtime_passed else 1
    )
    assert len(calls) == 1
    assert "runtime_verify.py" in calls[0][3]
    assert calls[0][1:3] == ["-I", "-B"]
    assert "--cpu-smoke" not in calls[0]
    report = json.loads(capsys.readouterr().out)
    assert report["workers_stopped_attested"] is False
    assert report["gpu_session_readiness"] == "not tested"
