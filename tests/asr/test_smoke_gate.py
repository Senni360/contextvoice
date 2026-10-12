"""The shared phonetics gate must never advertise incomplete or CPU smokes."""

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "scripts" / "asr_smoke.py"
SPEC = importlib.util.spec_from_file_location("asr_smoke_gate", SOURCE)
SMOKE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SMOKE)


def report():
    return {
        "status": "success",
        "device": "cuda",
        "duration_s": 5.0,
        "cuda_preflight": {
            "torch_cuda_available": True,
            "ort_available_providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
        },
        "engines": {
            name: {
                "effective_device": "cuda",
                "loaded_after_session": False,
                "cold": {"text": "Synthetic unit test speech"},
                "warm_no_context": {"text": "Synthetic unit test speech"},
                "warm_latency_ms": [1.0, 2.0, 3.0],
                "backend_diagnostics": diagnostics,
            }
            for name, diagnostics in [
                ("whisper", {"device": "cuda"}),
                ("parakeet", {"encoder": ["CUDAExecutionProvider", "CPUExecutionProvider"]}),
            ]
        },
    }


@pytest.mark.parametrize(
    "fault",
    [
        "cpu",
        "failure",
        "missing_engine",
        "wrong_duration",
        "preflight",
        "fallback",
        "empty_text",
        "no_warm_samples",
        "loaded",
    ],
)
def test_gpu_gate_rejects_incomplete_results(tmp_path, fault):
    data = deepcopy(report())
    if fault == "cpu":
        data["device"] = "cpu"
    elif fault == "failure":
        data["status"] = "failed"
    elif fault == "missing_engine":
        del data["engines"]["parakeet"]
    elif fault == "wrong_duration":
        data["duration_s"] = 4.9
    elif fault == "preflight":
        data["cuda_preflight"]["torch_cuda_available"] = False
    elif fault == "fallback":
        data["engines"]["parakeet"]["backend_diagnostics"]["encoder"] = ["CPUExecutionProvider"]
    elif fault == "empty_text":
        data["engines"]["whisper"]["cold"]["text"] = ""
    elif fault == "no_warm_samples":
        data["engines"]["whisper"]["warm_latency_ms"] = []
    elif fault == "loaded":
        data["engines"]["whisper"]["loaded_after_session"] = True
    marker = tmp_path / "synthetic-gpu-complete.json"
    with pytest.raises(ValueError):
        SMOKE.write_gpu_completion(data, marker)
    assert not marker.exists()


def test_gpu_gate_publishes_complete_report_atomically(tmp_path):
    marker = tmp_path / "synthetic-gpu-complete.json"
    data = report()
    SMOKE.write_gpu_completion(data, marker)
    assert json.loads(marker.read_text(encoding="utf-8")) == data
    assert not marker.with_suffix(".json.tmp").exists()
