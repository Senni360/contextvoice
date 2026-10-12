"""Hash ownership and runtime provenance fixtures; entirely offline and CPU-free."""

import base64
import csv
import hashlib
import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location(
    "runtime_verify_helper", SCRIPTS / "runtime_verify.py"
)
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)


class Distribution:
    def __init__(self, root, files, version="1.24.4", name="onnxruntime-gpu"):
        self.root, self.version, self.metadata = root, version, {"Name": name}
        output = io.StringIO()
        writer = csv.writer(output)
        for filename, value in files.items():
            digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).decode().rstrip("=")
            writer.writerow([filename, f"sha256={digest}", str(len(value))])
        writer.writerow([f"{self.metadata['Name']}.dist-info/RECORD", "", ""])
        self.record = output.getvalue()
        for filename, value in files.items():
            path = root / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
        path = root / f"{self.metadata['Name']}.dist-info/RECORD"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.record)

    def read_text(self, _):
        return self.record

    def locate_file(self, name):
        return self.root / name


def test_hash_audit_handles_space_comma_and_native_tampering(tmp_path):
    name = "onnxruntime/capi/native, with spaces.pyd"
    dist = Distribution(tmp_path, {name: b"gpu bytes"})
    assert verifier.audit_record(dist, tmp_path)["failures"] == []
    (tmp_path / name).write_bytes(b"cpu bytes")  # same size, different SHA256
    report = verifier.audit_record(dist, tmp_path)
    assert report["hashed"] == 1
    assert report["failures"] == [{"path": name, "reason": "hash or size mismatch"}]


def test_missing_record_file_and_outside_environment_fail(tmp_path):
    dist = Distribution(tmp_path, {"missing.dll": b"x"})
    (tmp_path / "missing.dll").unlink()
    report = verifier.audit_record(dist, tmp_path)
    assert report["failures"][0]["reason"] == "missing"
    dist.record += "../escape.dll,sha256=anything,1\n"
    report = verifier.audit_record(dist, tmp_path)
    assert report["failures"][-1]["reason"] == "outside environment"


@pytest.mark.parametrize("record", [None, "a,b\n", "a,,\na,,\n"])
def test_absent_malformed_duplicate_record_fail(tmp_path, record):
    dist = Distribution(tmp_path, {})
    dist.record = record
    with pytest.raises(ValueError):
        verifier.read_record(dist)


def runtime_fixture(monkeypatch, tmp_path):
    files = {
        "onnxruntime/__init__.py": b"same code",
        "onnxruntime/capi/onnxruntime_pybind11_state.pyd": b"cpu binary",
        "onnxruntime/capi/onnxruntime_providers_shared.dll": b"cpu shared",
        "onnxruntime.dist-info/METADATA": b"cpu metadata",
    }
    cpu = Distribution(tmp_path, files, name="onnxruntime")
    files.update(
        {
            "onnxruntime/capi/onnxruntime_pybind11_state.pyd": b"gpu binary",
            "onnxruntime/capi/onnxruntime_providers_shared.dll": b"gpu shared",
            "onnxruntime/capi/onnxruntime_providers_cuda.dll": b"cuda",
        }
    )
    del files["onnxruntime.dist-info/METADATA"]
    gpu = Distribution(tmp_path, files)
    monkeypatch.setattr(
        verifier.metadata, "distribution", lambda name: cpu if name == "onnxruntime" else gpu
    )
    monkeypatch.setattr(verifier.metadata, "distributions", lambda: [cpu, gpu])
    monkeypatch.setattr(verifier.sys, "prefix", str(tmp_path))
    ort = ModuleType("onnxruntime")
    ort.__version__, ort.__file__ = "1.24.4", str(tmp_path / "onnxruntime/__init__.py")
    ort.get_available_providers = lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"]
    capi = ModuleType("onnxruntime.capi")
    native = ModuleType("onnxruntime.capi.onnxruntime_pybind11_state")
    native.__file__ = str(tmp_path / "onnxruntime/capi/onnxruntime_pybind11_state.pyd")
    capi.onnxruntime_pybind11_state = native
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnxruntime.capi", capi)
    return cpu, gpu, ort, native


def test_gpu_last_permits_expected_cpu_overlap_hash_differences(monkeypatch, tmp_path):
    runtime_fixture(monkeypatch, tmp_path)
    report = verifier.verify("1.24.4")
    assert report["passed"] is True
    assert report["overlapping_paths"] == 3
    assert len(report["onnxruntime"]["record"]["failures"]) == 2
    assert report["import"]["gpu_session_readiness"] == "not tested"
    assert "cpu_smoke" not in report


def test_native_hash_catches_cpu_overwrite_even_with_same_version_and_providers(
    monkeypatch, tmp_path
):
    runtime_fixture(monkeypatch, tmp_path)
    (tmp_path / "onnxruntime/capi/onnxruntime_pybind11_state.pyd").write_bytes(b"cpu binary")
    report = verifier.verify("1.24.4")
    assert report["import"]["version"] == "1.24.4"
    assert "CUDAExecutionProvider" in report["import"]["providers"]
    assert report["passed"] is False
    assert "Installed files do not match the GPU wheel RECORD" in report["errors"]


def test_damaged_cpu_exclusive_metadata_is_rejected(monkeypatch, tmp_path):
    runtime_fixture(monkeypatch, tmp_path)
    (tmp_path / "onnxruntime.dist-info/METADATA").write_bytes(b"broken metadata")
    report = verifier.verify("1.24.4")
    assert report["onnxruntime-gpu"]["record"]["failures"] == []
    assert "CPU distribution has damaged exclusive files" in report["errors"]
    assert report["passed"] is False


@pytest.mark.parametrize("failure", ["version", "metadata", "providers", "origin", "duplicate"])
def test_import_metadata_and_provenance_failures(monkeypatch, tmp_path, failure):
    cpu, gpu, ort, native = runtime_fixture(monkeypatch, tmp_path)
    if failure == "version":
        ort.__version__ = "1.31.0"
    elif failure == "metadata":
        cpu.version = "1.31.0"
    elif failure == "providers":
        ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    elif failure == "origin":
        native.__file__ = str(tmp_path / "unrelated.pyd")
    else:
        monkeypatch.setattr(verifier.metadata, "distributions", lambda: [cpu, gpu, gpu])
    assert verifier.verify("1.24.4")["passed"] is False


def test_malformed_record_report_fails_without_crashing(monkeypatch, tmp_path):
    _, gpu, _, _ = runtime_fixture(monkeypatch, tmp_path)
    gpu.record = None
    assert verifier.verify("1.24.4")["passed"] is False


def test_cpu_smoke_never_runs_when_ownership_is_wrong(monkeypatch, tmp_path):
    _, _, ort, _ = runtime_fixture(monkeypatch, tmp_path)
    ort.__version__ = "1.31.0"
    monkeypatch.setattr(verifier, "cpu_smoke", lambda _: pytest.fail("Unexpected session"))
    assert verifier.verify("1.24.4", smoke=True)["passed"] is False
