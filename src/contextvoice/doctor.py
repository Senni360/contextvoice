"""Read-only runtime inventory; no model loads, downloads, .env reads or paid calls."""

from __future__ import annotations

import argparse
import contextlib
import importlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import shutil
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

DATA_ROOT = r"D:\contextvoice-data"
SHARED_PYTHON = r"D:\contextvoice-data\venv\Scripts\python.exe"
PACKAGES = (
    "contextvoice",
    "numpy",
    "torch",
    "torchaudio",
    "faster-whisper",
    "ctranslate2",
    "onnx-asr",
    "onnxruntime",
    "onnxruntime-gpu",
    "transformers",
    "huggingface-hub",
    "openai-whisper",
    "soundfile",
    "phonemizer",
    "espeakng-loader",
    "kokoro-onnx",
    "fastapi",
    "uvicorn",
    "httpx",
    "pytest",
)
SECRET_NAMES = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
SECRET_PATTERN = re.compile(
    r"(?:^|_)(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIALS?)(?:$|_)", re.IGNORECASE
)


def _stat(path: Path) -> dict:
    try:
        value = path.stat()
        return {
            "exists": True,
            "is_file": path.is_file(),
            "bytes": value.st_size,
            "mtime": value.st_mtime,
        }
    except FileNotFoundError:
        return {"exists": False, "is_file": False}


def _disk_free(path: Path) -> int:
    # Missing directories can still have a measurable containing volume.
    while not path.exists() and path.parent != path:
        path = path.parent
    return shutil.disk_usage(path).free


@dataclass
class Probes:
    """Inject every external dependency for offline tests; importing this module is lazy."""

    environ: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))
    version: Callable = importlib.metadata.version
    importer: Callable = importlib.import_module
    stat: Callable = _stat
    disk_free: Callable = _disk_free
    read_text: Callable = lambda path: path.read_text(encoding="utf-8")
    glob: Callable = lambda path, pattern: sorted(path.glob(pattern))
    which: Callable = shutil.which
    now: Callable = time.time
    executable: str = sys.executable
    prefix: str = sys.prefix
    python_version: str = platform.python_version()
    system: str = platform.system()


def _attempt(function: Callable, *args) -> tuple[Any, str | None]:
    # Never serialize exceptions: DLL/import errors can contain paths or credentials.
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return function(*args), None
    except Exception as error:  # noqa: BLE001 - unavailable probes are diagnostic results
        return None, type(error).__name__


def _on_d(path: str) -> bool:
    return PureWindowsPath(path).drive.casefold() == "d:"


def _same_path(left: str, right: str) -> bool:
    return str(PureWindowsPath(left)).casefold() == str(PureWindowsPath(right)).casefold()


def _path_info(path: Path, probes: Probes) -> dict:
    result, error = _attempt(probes.stat, path)
    return {
        "path": str(path),
        "on_d_drive": _on_d(str(path)),
        "status": "ERROR" if error else "PRESENT" if result["exists"] else "MISSING",
        "error_type": error,
    }


def _assets(probes: Probes, directory: Path, files: tuple[str, ...]) -> dict:
    result = _path_info(directory, probes)
    present, missing = [], []
    for name in files:
        state, error = _attempt(probes.stat, directory / name)
        (
            present if not error and state["is_file"] and state.get("bytes", 0) > 0 else missing
        ).append(name)
    result.update(
        present_files=present,
        missing_files=missing,
        asset_status="PRESENT" if not missing else "INCOMPLETE",
        inference_readiness="NOT_TESTED",
    )
    return result


def _torch(probes: Probes) -> dict:
    def inspect():
        torch = probes.importer("torch")
        available = bool(torch.cuda.is_available())
        devices = []
        if available:
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                devices.append(
                    {
                        "index": index,
                        "name": props.name,
                        "total_memory_bytes": int(props.total_memory),
                    }
                )
        return {
            "status": "PRESENT",
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": available,
            "devices": devices,
            "inference_readiness": "NOT_TESTED",
        }

    result, error = _attempt(inspect)
    return (
        result
        if not error
        else {
            "status": "ERROR",
            "error_type": error,
            "cuda_available": None,
            "inference_readiness": "NOT_TESTED",
        }
    )


def _ort(probes: Probes, overlap: bool) -> dict:
    def inspect():
        ort = probes.importer("onnxruntime")
        return {
            "status": "PRESENT",
            "version": ort.__version__,
            "providers": list(ort.get_available_providers()),
            "preload_dlls_available": callable(getattr(ort, "preload_dlls", None)),
        }

    result, error = _attempt(inspect)
    result = result if not error else {"status": "ERROR", "error_type": error, "providers": []}
    result.update(
        distribution_overlap=overlap,
        session_readiness="NOT_TESTED",
        dll_bootstrap="Before creating a CUDA session, import torch; when available, "
        "call onnxruntime.preload_dlls(). Match the ORT wheel's CUDA/cuDNN requirements "
        "to PyTorch. Listed providers do not prove DLL/session initialization.",
        reference="https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html",
    )
    return result


def _ledger(probes: Probes, path: Path) -> dict:
    result = {
        "path": str(path),
        "cloud_calls": "DISABLED_IN_DOCTOR",
        "consistency": "UNLOCKED_SNAPSHOT",
        "stale_after_seconds": 86400,
    }
    try:
        budget = float(probes.environ.get("OPENROUTER_BUDGET_USD", "20"))
        if not math.isfinite(budget) or budget < 0:
            raise ValueError
        result["configured_budget_usd"] = budget
    except (TypeError, ValueError):
        result.update(status="INVALID_BUDGET", remaining_usd=None)
        return result
    state, error = _attempt(probes.stat, path)
    if error:
        return {**result, "status": "UNREADABLE", "error_type": error, "remaining_usd": None}
    if not state["exists"]:
        return {
            **result,
            "status": "MISSING",
            "recorded_usd": None,
            "remaining_usd": None,
            "stale": None,
            "note": "Missing ledger is not proof of zero historical spend.",
        }
    content, error = _attempt(probes.read_text, path)
    if error:
        return {**result, "status": "UNREADABLE", "error_type": error, "remaining_usd": None}
    total, rows, reservations = 0.0, 0, {}
    try:
        for line in content.splitlines():
            row = json.loads(line)
            cost = float(row.get("cost_usd", 0))
            if not math.isfinite(cost):
                raise ValueError
            total += cost
            if not math.isfinite(total):
                raise ValueError
            rows += 1
            request_id = row.get("request_id")
            if request_id is not None and not isinstance(request_id, str):
                raise ValueError
            if row.get("status") == "reserved" and request_id:
                reservations[request_id] = float(row.get("t", 0))
            elif row.get("status") in {"settled", "rejected"}:
                reservations.pop(request_id, None)
        if any(not math.isfinite(stamp) for stamp in reservations.values()):
            raise ValueError
    except (ValueError, TypeError, AttributeError):
        return {
            **result,
            "status": "CORRUPT",
            "remaining_usd": None,
            "note": "Repair/reconcile the ledger with the lead; never erase reservations.",
        }
    now = probes.now()
    total = max(0.0, total)
    result.update(
        status="EXHAUSTED" if total >= budget else "SNAPSHOT",
        rows=rows,
        recorded_usd=total,
        remaining_usd=max(0.0, budget - total),
        stale=now - state["mtime"] > 86400,
        unresolved_reservations=len(reservations),
        stale_reservations=sum(now - stamp > 3600 for stamp in reservations.values()),
        note="Reservations remain charged regardless of age. Snapshot does not authorize calls.",
    )
    return result


def _redact(value: Any, environment: Mapping[str, str]) -> Any:
    secrets = sorted(
        {v for k, v in environment.items() if SECRET_PATTERN.search(k) and v}, key=len, reverse=True
    )

    def clean(item):
        if isinstance(item, str):
            for secret in secrets:
                item = item.replace(secret, "[REDACTED]")
            # Embedded credentials in a configured URL/path should not be printed either.
            return re.sub(r"(https?://)[^/@\s]+:[^/@\s]+@", r"\1[REDACTED]@", item)
        if isinstance(item, dict):
            return {key: clean(val) for key, val in item.items()}
        if isinstance(item, list):
            return [clean(val) for val in item]
        return item

    return clean(value)


def collect_report(probes: Probes | None = None, *, runtime: bool = True) -> dict:
    """Collect metadata and optional lightweight torch/ORT imports, without inference."""
    probes = probes or Probes()
    root = Path(probes.environ.get("CONTEXTVOICE_DATA", DATA_ROOT))
    packages = {}
    for name in PACKAGES:
        value, error = _attempt(probes.version, name)
        packages[name] = {
            "status": "MISSING"
            if error == "PackageNotFoundError"
            else "ERROR"
            if error
            else "PRESENT",
            "version": value,
        }
    paths = {
        "data": root,
        "models": root / "models",
        "datasets": root / "datasets",
        "runs": root / "runs",
    }
    for variable, default in {
        "HF_HOME": "hf_cache",
        "TORCH_HOME": "torch_cache",
        "XDG_CACHE_HOME": "cache",
        "NUMBA_CACHE_DIR": "numba_cache",
        "TIKTOKEN_CACHE_DIR": "tokenizer_cache",
        "UV_CACHE_DIR": "venv-cache",
    }.items():
        paths[variable] = Path(probes.environ.get(variable, str(root / default)))
    storage = {name: _path_info(path, probes) for name, path in paths.items()}
    for name in paths:
        storage[name]["source"] = (
            "PROCESS_ENVIRONMENT" if name in probes.environ else "PROJECT_DEFAULT"
        )
    storage["data"]["source"] = (
        "PROCESS_ENVIRONMENT" if "CONTEXTVOICE_DATA" in probes.environ else "PROJECT_DEFAULT"
    )
    free, error = _attempt(probes.disk_free, root)
    storage["data"].update(free_bytes=free, disk_error_type=error)
    shared = _path_info(Path(SHARED_PYTHON), probes)
    shared["active"] = _same_path(probes.executable, SHARED_PYTHON)
    shared["packages_checked_in"] = "CURRENT_INTERPRETER"
    models = {
        "whisper_large_v3_turbo": _assets(
            probes,
            root / "models/whisper/large-v3-turbo",
            ("model.bin", "config.json", "tokenizer.json", "vocabulary.json"),
        ),
        "parakeet": _assets(
            probes,
            root / "models/parakeet",
            ("config.json", "vocab.txt", "encoder-model.onnx", "decoder_joint-model.onnx"),
        ),
        "kokoro": _assets(probes, root / "models/kokoro", ("kokoro-v1.0.onnx", "voices-v1.0.bin")),
    }
    # HF snapshots can be cached at several revisions; none are loaded or hashed here.
    snapshots, error = _attempt(
        probes.glob,
        root / "models/phonetics",
        "models--facebook--wav2vec2-xlsr-53-espeak-cv-ft/snapshots/*",
    )
    models["phonetics"] = {
        "path": str(root / "models/phonetics"),
        "inference_readiness": "NOT_TESTED",
        "snapshots": [
            _assets(probes, path, ("config.json", "pytorch_model.bin"))
            for path in (snapshots or [])[:20]
        ],
        "error_type": error,
    }
    overlap = all(
        packages[name]["status"] == "PRESENT" for name in ("onnxruntime", "onnxruntime-gpu")
    )
    tools = {}
    for name in ("ffmpeg", "ollama"):
        executable, error = _attempt(probes.which, name)
        tools[name] = {
            "status": "ERROR" if error else "PRESENT" if executable else "MISSING",
            "executable": executable,
            "error_type": error,
            "execution": "NOT_TESTED",
        }
    tools["ollama"].update(
        server="NOT_TESTED",
        local_models="NOT_TESTED",
        advice="Run ollama list locally; executable presence does not prove server/model readiness.",
    )
    issues = []
    if overlap:
        issues.append(
            "Both onnxruntime and onnxruntime-gpu are installed into the same namespace; "
            "coordinate a single-distribution repair with the lead, then rerun doctor."
        )
    if not shared["active"]:
        issues.append(
            "Current interpreter differs from the shared venv; rerun with its python.exe."
        )
    if any(not info["on_d_drive"] for info in storage.values()):
        issues.append(
            "Some data/cache paths are outside D:; set the documented environment paths before downloads."
        )
    if packages["openai-whisper"]["status"] != "PRESENT":
        issues.append(
            "Research decoder needs optional openai-whisper; faster-whisper is a separate backend."
        )
    report = {
        "schema_version": 1,
        "checked_at_unix": probes.now(),
        "mode": "LIGHTWEIGHT_RUNTIME" if runtime else "METADATA_ONLY",
        "python": {
            "version": probes.python_version,
            "executable": probes.executable,
            "prefix": probes.prefix,
            "system": probes.system,
        },
        "packages": packages,
        "shared_venv": shared,
        "storage": storage,
        "models": models,
        "torch": _torch(probes) if runtime else {"status": "NOT_TESTED"},
        "onnxruntime": _ort(probes, overlap)
        if runtime
        else {"status": "NOT_TESTED", "distribution_overlap": overlap},
        "tools": tools,
        "keys": {
            name: "PRESENT" if probes.environ.get(name, "").strip() else "MISSING"
            for name in SECRET_NAMES
        },
        "key_source": "PROCESS_ENVIRONMENT_ONLY; .env is never read",
        "budget": _ledger(probes, root / "runs/spend.jsonl"),
        "pipeline": {
            "server": "NOT_TESTED",
            "model_readiness": "NOT_TESTED",
            "note": "A lazy server's health endpoint only proves process/configuration health; "
            "actual readiness requires successful nonempty audio inference.",
        },
        "issues": issues,
    }
    if runtime:
        if report["torch"].get("cuda_available") is False:
            issues.append(
                "Torch CUDA is unavailable; choose CPU explicitly or verify the CUDA wheel and driver."
            )
        elif report["torch"].get("cuda_available") is None:
            issues.append(
                "Torch import/probe failed; inspect package installation before inference."
            )
        if "CUDAExecutionProvider" not in report["onnxruntime"]["providers"]:
            issues.append(
                "ORT does not advertise CUDA; use CPU explicitly or review the GPU distribution/DLL setup."
            )
    if any(models[name]["missing_files"] for name in ("whisper_large_v3_turbo", "parakeet")):
        issues.append(
            "Some ASR assets are missing/empty; explicitly run scripts/asr_download.py when needed."
        )
    return _redact(report, probes.environ)


def format_console(report: dict) -> str:
    lines = [
        f"ContextVoice runtime doctor ({report['mode']})",
        f"Python {report['python']['version']}: {report['python']['executable']}",
        f"Shared venv: {report['shared_venv']['status']}; active={report['shared_venv']['active']}",
    ]
    for name, info in report["packages"].items():
        lines.append(f"Package {name}: {info['version'] or info['status']}")
    lines.append(f"Torch: {json.dumps(report['torch'])}")
    lines.append(f"ORT: {json.dumps(report['onnxruntime'])}")
    for name, info in report["storage"].items():
        free = (
            f"; free={info['free_bytes'] / 2**30:.1f} GiB"
            if info.get("free_bytes") is not None
            else ""
        )
        lines.append(
            f"Path {name}: {info['path']} ({info['status']}; D:={info['on_d_drive']}){free}"
        )
    for name, info in report["models"].items():
        lines.append(f"Model {name}: {json.dumps(info)}")
    for name, info in report["tools"].items():
        lines.append(f"Tool {name}: {json.dumps(info)}")
    lines.extend(f"Key {name}: {state}" for name, state in report["keys"].items())
    lines.append(report["key_source"])
    lines.append(f"Budget: {json.dumps(report['budget'])}")
    lines.append(report["pipeline"]["note"])
    lines.extend(f"Action: {issue}" for issue in report["issues"])
    lines.append("See docs/RUNTIME.md for explicit install/asset commands. No inference was run.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit a JSON inventory to stdout")
    parser.add_argument("--metadata-only", action="store_true", help="Skip torch and ORT imports")
    args = parser.parse_args(argv)
    report = collect_report(runtime=not args.metadata_only)
    print(json.dumps(report, indent=2) if args.json else format_console(report))
    # This is an inventory, not a selected pipeline's readiness gate.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
