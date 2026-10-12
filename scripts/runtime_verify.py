"""Read-only ONNX Runtime ownership audit; no project imports or GPU sessions."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import json
import sys
from importlib import metadata
from pathlib import Path


def read_record(dist: metadata.Distribution) -> dict[str, tuple[str, str]]:
    record = dist.read_text("RECORD")
    if not record:
        raise ValueError("Distribution has no wheel RECORD")
    rows = {}
    for row in csv.reader(io.StringIO(record)):
        if len(row) != 3 or not row[0] or row[0] in rows:
            raise ValueError("Malformed or duplicate RECORD entry")
        rows[row[0]] = (row[1], row[2])
    return rows


def audit_record(dist: metadata.Distribution, prefix: Path) -> dict:
    """Compare installed bytes to every hashed RECORD entry, including native DLLs."""
    records = read_record(dist)
    result = {"entries": len(records), "hashed": 0, "unhashed": [], "failures": []}
    for name, (digest, size) in records.items():
        path = Path(dist.locate_file(name)).resolve()
        if not path.is_relative_to(prefix.resolve()):
            result["failures"].append({"path": name, "reason": "outside environment"})
            continue
        if not path.is_file():
            result["failures"].append({"path": name, "reason": "missing"})
            continue
        if not digest:
            result["unhashed"].append(name)
            continue
        result["hashed"] += 1
        try:
            algorithm, expected = digest.split("=", 1)
            if algorithm != "sha256":
                raise ValueError("Expected wheel sha256 hash")
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(chunk)
            actual = base64.urlsafe_b64encode(hasher.digest()).decode().rstrip("=")
            if actual != expected or (size and path.stat().st_size != int(size)):
                result["failures"].append({"path": name, "reason": "hash or size mismatch"})
        except (OSError, ValueError) as exc:
            result["failures"].append({"path": name, "reason": str(exc)})
    return result


# Hand-encoded ONNX ModelProto: IR 8, opset 13, Identity(float[1] x -> y).
# No external model, onnx/protobuf import, network, or trained parameters.
IDENTITY_MODEL = bytes.fromhex(
    "08083a370a100a017812017922084964656e74697479120167"
    "5a0f0a0178120a0a08080112040a020801"
    "620f0a0179120a0a08080112040a0208014202100d"
)


def cpu_smoke(ort) -> dict:
    import numpy as np

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        IDENTITY_MODEL, sess_options=options, providers=["CPUExecutionProvider"]
    )
    session.disable_fallback()
    value = np.array([1.25], dtype=np.float32)
    output = session.run(["y"], {"x": value})[0]
    providers = session.get_providers()
    if providers != ["CPUExecutionProvider"] or not np.array_equal(value, output):
        raise ValueError("CPU Identity session did not produce the expected result")
    return {"passed": True, "providers": providers, "input": [1.25], "output": output.tolist()}


def verify(version: str, smoke: bool = False) -> dict:
    report = {"expected_version": version, "python": sys.executable, "errors": []}
    errors = report["errors"]
    distributions = {}
    for name in ("onnxruntime", "onnxruntime-gpu"):
        try:
            dist = metadata.distribution(name)
            duplicates = [
                d.version
                for d in metadata.distributions()
                if d.metadata.get("Name", "").lower().replace("_", "-") == name
            ]
            report[name] = {"version": dist.version, "metadata_versions": duplicates}
            if duplicates != [version]:
                errors.append(f"{name} metadata must contain exactly one {version} distribution")
            report[name]["record"] = audit_record(dist, Path(sys.prefix))
            distributions[name] = dist
        except (metadata.PackageNotFoundError, ValueError, OSError) as exc:
            errors.append(f"{name}: {exc}")
    gpu = distributions.get("onnxruntime-gpu")
    cpu = distributions.get("onnxruntime")
    if gpu and cpu:
        gpu_records, cpu_records = read_record(gpu), read_record(cpu)
        report["overlapping_paths"] = len(gpu_records.keys() & cpu_records.keys())
        failures = report["onnxruntime-gpu"]["record"]["failures"]
        if failures:
            errors.append("Installed files do not match the GPU wheel RECORD")
        # CPU-owned exclusive files still have to match. Overlapping CPU hashes
        # can legitimately differ because the GPU wheel owns the imported code.
        exclusive_failures = [
            f for f in report["onnxruntime"]["record"]["failures"] if f["path"] not in gpu_records
        ]
        if exclusive_failures:
            errors.append("CPU distribution has damaged exclusive files")
        native = [name for name in gpu_records if name.endswith((".dll", ".pyd"))]
        report["gpu_native_paths"] = native
        required = {
            "onnxruntime/capi/onnxruntime_pybind11_state.pyd",
            "onnxruntime/capi/onnxruntime_providers_cuda.dll",
            "onnxruntime/capi/onnxruntime_providers_shared.dll",
        }
        if not required.issubset(native) or any(not gpu_records[n][0] for n in native):
            errors.append("GPU RECORD lacks hashed Windows native runtime files")
    try:
        import onnxruntime as ort
        from onnxruntime.capi import onnxruntime_pybind11_state as native_module

        report["import"] = {
            "version": ort.__version__,
            "file": ort.__file__,
            "native_file": native_module.__file__,
            "providers": ort.get_available_providers(),
            "gpu_session_readiness": "not tested",
        }
        if ort.__version__ != version:
            errors.append("Imported ONNX Runtime version differs from project pins")
        if gpu:
            for module, relative in (
                (ort, "onnxruntime/__init__.py"),
                (native_module, "onnxruntime/capi/onnxruntime_pybind11_state.pyd"),
            ):
                if Path(module.__file__).resolve() != Path(gpu.locate_file(relative)).resolve():
                    errors.append(f"Imported {relative} is outside the GPU distribution")
        if not {"CPUExecutionProvider", "CUDAExecutionProvider"}.issubset(
            report["import"]["providers"]
        ):
            errors.append("Imported runtime lacks the expected CPU/CUDA provider names")
        if smoke and not errors:
            report["cpu_smoke"] = cpu_smoke(ort)
    except Exception as exc:  # noqa: BLE001 -- ORT pybind defines custom native exceptions.
        errors.append(f"Runtime import / CPU smoke failed: {type(exc).__name__}: {exc}")
    report["passed"] = not errors
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    report = verify(args.version, args.cpu_smoke)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
