"""Adversarial wheel checks and pure runtime installer planning, all offline."""

import base64
import csv
import hashlib
import importlib.util
import io
import sys
import zipfile
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts"))
from release_audit_artifact import audit_wheel, source_contract


def make_project(root):
    (root / "scripts").mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        (root / name).write_bytes((PROJECT / name).read_bytes())
    (root / "scripts/runtime_install.py").write_bytes(
        (PROJECT / "scripts/runtime_install.py").read_bytes()
    )
    (root / "web").mkdir()
    (root / "web/index.html").write_text('<script src="./console.js"></script>')
    (root / "web/console.js").write_text("'use strict';")
    (root / "web/console.css").write_text("body { color: black; }")
    return root


def wheel(root, extra=None, *, missing_asset=False, corrupt=False):
    info = "contextvoice-0.1.0.dist-info"
    payloads = {
        "contextvoice/__init__.py": b'"""ContextVoice."""',
        f"{info}/METADATA": b"Name: contextvoice\nVersion: 0.1.0\nRequires-Python: >=3.12,<3.13\n"
        b"Requires-Dist: onnxruntime==1.24.4\nRequires-Dist: onnxruntime-gpu==1.24.4\n"
        b'Provides-Extra: research\nRequires-Dist: openai-whisper; extra == "research"\n',
        f"{info}/entry_points.txt": b"[console_scripts]\ncontextvoice = contextvoice.cli:app\n",
    }
    for path in (root / "web").iterdir():
        if not (missing_asset and path.suffix == ".css"):
            payloads[f"contextvoice/web/{path.name}"] = path.read_bytes()
    payloads.update(extra or {})
    record = io.StringIO()
    writer = csv.writer(record)
    for name, data in payloads.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        writer.writerow([name, "sha256=" + digest, len(data)])
    writer.writerow([f"{info}/RECORD", "", ""])
    payloads[f"{info}/RECORD"] = record.getvalue().encode()
    if corrupt:
        payloads["contextvoice/__init__.py"] = b"changed after RECORD"
    output = root / "example.whl"
    with zipfile.ZipFile(output, "w") as archive:
        for name, data in payloads.items():
            archive.writestr(name, data)
    return output


def test_complete_wheel(tmp_path):
    project = make_project(tmp_path)
    result = audit_wheel(wheel(project), project)
    assert result["assets"] == ["console.css", "console.js", "index.html"]
    assert result["record_hashed"] == result["members"] - 1


@pytest.mark.parametrize(
    "member",
    [
        "contextvoice/.env",
        "contextvoice/.env.local",
        "contextvoice/models/model.onnx",
        "contextvoice/datasets/private.json",
        "contextvoice/runs/report.json",
        "contextvoice/cache/blob",
        "contextvoice/audio.wav",
        "contextvoice/private/secret.txt",
        "../escape",
        "/absolute",
        "C:/Users/example/file",
        "contextvoice\\bad",
    ],
)
def test_private_or_unsafe_payload_rejected(tmp_path, member):
    project = make_project(tmp_path)
    with pytest.raises(ValueError):
        audit_wheel(wheel(project, {member: b"synthetic"}), project)


@pytest.mark.parametrize("option", ["missing_asset", "corrupt"])
def test_asset_or_record_damage_rejected(tmp_path, option):
    project = make_project(tmp_path)
    with pytest.raises(ValueError):
        audit_wheel(wheel(project, **{option: True}), project)


def test_asset_absolute_user_path_rejected(tmp_path):
    project = make_project(tmp_path)
    (project / "web/console.js").write_text('const path = "C:/Users/example/web/style.css";')
    with pytest.raises(ValueError, match="Personal absolute path"):
        audit_wheel(wheel(project), project)


@pytest.mark.parametrize(
    "reference", ["./missing.mjs", "https://cdn.example/app.mjs", "../private.mjs"]
)
def test_unavailable_or_external_static_dependency_rejected(tmp_path, reference):
    project = make_project(tmp_path)
    (project / "web/console.js").write_text(f'import {{ value }} from "{reference}";')
    with pytest.raises(ValueError, match="UI static dependency"):
        audit_wheel(wheel(project), project)


def test_normalized_metadata_specifiers_and_extra_quotes(tmp_path):
    project = make_project(tmp_path)
    artifact = wheel(project)
    with zipfile.ZipFile(artifact) as archive:
        value = archive.read("contextvoice-0.1.0.dist-info/METADATA")
    value = value.replace(b">=3.12,<3.13", b"<3.13,>=3.12").replace(b'"research"', b"'research'")
    result = audit_wheel(wheel(project, {"contextvoice-0.1.0.dist-info/METADATA": value}), project)
    assert result["passed"]


def test_source_lock_and_gpu_last_planner():
    result = source_contract(PROJECT)
    assert result["locked"]["torch"].endswith("+cu128")
    spec = importlib.util.spec_from_file_location(
        "audit_runtime_installer", PROJECT / "scripts/runtime_install.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.read_pins(PROJECT) == "1.24.4"
    commands = module.build_commands(
        "uv", Path("D:/isolated/Scripts/python.exe"), "1.24.4", sync=True, repair=True, offline=True
    )
    assert commands[0][1:3] == ["sync", "--locked"]
    assert commands[-2][-1] == "onnxruntime==1.24.4"
    assert commands[-1][-1] == "onnxruntime-gpu==1.24.4"
    assert all("--no-deps" in command and "--offline" in command for command in commands[-2:])


def test_wheel_python_bound_mismatch_rejected(tmp_path):
    project = make_project(tmp_path)
    metadata = b"Name: contextvoice\nVersion: 0.1.0\nRequires-Python: >=3.10\n"
    with pytest.raises(ValueError, match="Python bounds"):
        audit_wheel(wheel(project, {"contextvoice-0.1.0.dist-info/METADATA": metadata}), project)
