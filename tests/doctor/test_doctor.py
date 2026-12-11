"""Offline probes: no installed ML packages, models, network or GPU required."""

import importlib.metadata
import json
import sys
from types import SimpleNamespace

import pytest

from contextvoice import doctor


def missing(name):
    raise importlib.metadata.PackageNotFoundError(name)


def unavailable(name):
    raise ModuleNotFoundError(name)


def fake_probes(**overrides):
    values = {
        "environ": {"CONTEXTVOICE_DATA": r"C:\cv-data"},
        "version": missing,
        "importer": unavailable,
        "stat": lambda path: {"exists": False, "is_file": False},
        "disk_free": lambda path: 123 * 2**30,
        "glob": lambda path, pattern: [],
        "read_text": lambda path: pytest.fail("Unexpected file read"),
        "which": lambda name: None,
        "now": lambda: 100000,
        "executable": r"C:\project\.venv\Scripts\python.exe",
        "prefix": r"C:\project\.venv",
        "system": "Windows",
        "python_version": "3.12.13",
    }
    values.update(overrides)
    return doctor.Probes(**values)


def test_import_and_metadata_only_are_lazy():
    before = set(sys.modules)
    probes = fake_probes(importer=lambda name: pytest.fail("Runtime import requested"))
    report = doctor.collect_report(probes, runtime=False)
    assert report["torch"]["status"] == "NOT_TESTED"
    assert report["packages"]["torch"]["status"] == "MISSING"
    assert "contextvoice.config" not in set(sys.modules) - before
    assert "torch" not in set(sys.modules) - before


def test_missing_packages_tools_and_models_still_make_useful_report():
    report = doctor.collect_report(fake_probes())
    assert report["torch"]["error_type"] == "ModuleNotFoundError"
    assert report["onnxruntime"]["providers"] == []
    assert report["tools"]["ffmpeg"]["status"] == "MISSING"
    assert report["models"]["whisper_large_v3_turbo"]["asset_status"] == "INCOMPLETE"
    assert report["budget"]["recorded_usd"] is None
    assert report["storage"]["data"]["free_bytes"] == 123 * 2**30
    assert "No inference was run" in doctor.format_console(report)


@pytest.mark.parametrize("gpu", [False, True])
def test_cpu_gpu_and_ort_are_availability_only(gpu):
    def forbidden(*args):
        pytest.fail("No tensor allocation, model/session creation, or DLL preload")

    torch = SimpleNamespace(
        __version__="2.11.0+cu128",
        version=SimpleNamespace(cuda="12.8"),
        cuda=SimpleNamespace(
            is_available=lambda: gpu,
            device_count=lambda: 1,
            get_device_properties=lambda index: SimpleNamespace(
                name="RTX 3060", total_memory=12 * 2**30
            ),
        ),
        tensor=forbidden,
    )
    ort = SimpleNamespace(
        __version__="1.31.0",
        preload_dlls=forbidden,
        InferenceSession=forbidden,
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    imports = []

    def importer(name):
        imports.append(name)
        return {"torch": torch, "onnxruntime": ort}[name]

    report = doctor.collect_report(fake_probes(importer=importer, version=lambda name: "1.0"))
    assert imports == ["torch", "onnxruntime"]
    assert report["torch"]["cuda_available"] is gpu
    assert len(report["torch"]["devices"]) == int(gpu)
    assert report["onnxruntime"]["distribution_overlap"]
    assert report["onnxruntime"]["session_readiness"] == "NOT_TESTED"
    assert report["pipeline"]["model_readiness"] == "NOT_TESTED"


def test_data_root_comes_from_environment(tmp_path):
    probes = fake_probes(environ={"CONTEXTVOICE_DATA": str(tmp_path)})
    report = doctor.collect_report(probes, runtime=False)
    assert report["storage"]["data"]["path"] == str(tmp_path)
    assert report["storage"]["data"]["source"] == "PROCESS_ENVIRONMENT"
    assert report["storage"]["HF_HOME"]["under_data_root"]


def test_cache_outside_data_root_is_reported(tmp_path):
    probes = fake_probes(
        environ={"CONTEXTVOICE_DATA": str(tmp_path / "data"), "HF_HOME": str(tmp_path / "hf")}
    )
    report = doctor.collect_report(probes, runtime=False)
    assert not report["storage"]["HF_HOME"]["under_data_root"]
    assert report["storage"]["models"]["under_data_root"]
    assert any("outside the data root (HF_HOME)" in issue for issue in report["issues"])


def test_tokenizer_cache_is_a_path_not_a_secret():
    cache = r"D:\contextvoice-data\tokenizer_cache"
    probes = fake_probes(environ={"TIKTOKEN_CACHE_DIR": cache})
    report = doctor.collect_report(probes, runtime=False)
    assert report["storage"]["TIKTOKEN_CACHE_DIR"]["path"] == cache
    assert report["storage"]["TIKTOKEN_CACHE_DIR"]["source"] == "PROCESS_ENVIRONMENT"


def test_secret_values_and_exception_messages_never_escape(capsys):
    secret = "sk-runtime-doctor-fake-secret"
    environment = {
        "OPENROUTER_API_KEY": secret,
        "HF_TOKEN": "hf-test-private-token",
        "DATABASE_PASSWORD": "password-example",
        "OPENAI_API_KEY": "   ",
        "HF_HOME": f"D:/cache/{secret}",
    }

    def noisy(name):
        print(secret)
        print(environment["HF_TOKEN"], file=sys.stderr)
        raise RuntimeError(f"Credentials: {secret}")

    report = doctor.collect_report(fake_probes(environ=environment, importer=noisy))
    output = json.dumps(report) + doctor.format_console(report)
    assert secret not in output
    assert environment["HF_TOKEN"] not in output
    assert "password-example" not in output
    assert "[REDACTED]" in output
    assert report["keys"]["OPENROUTER_API_KEY"] == "PRESENT"
    assert report["keys"]["OPENAI_API_KEY"] == "MISSING"
    assert set(report["keys"].values()) <= {"PRESENT", "MISSING"}
    assert capsys.readouterr() == ("", "")


def ledger_report(lines, **environment):
    probes = fake_probes(
        environ=environment,
        stat=lambda path: {"exists": True, "is_file": True, "bytes": 100, "mtime": 0},
        read_text=lambda path: "\n".join(json.dumps(line) for line in lines),
    )
    return doctor.collect_report(probes, runtime=False)["budget"]


def test_stale_ledger_reservations_remain_charged():
    result = ledger_report(
        [
            {"request_id": "finished", "status": "reserved", "t": 1, "cost_usd": 2},
            {"request_id": "finished", "status": "settled", "t": 2, "cost_usd": -1.5},
            {"request_id": "stale", "status": "reserved", "t": 3, "cost_usd": 4},
        ],
        OPENROUTER_BUDGET_USD="5",
    )
    assert result["recorded_usd"] == 4.5
    assert result["remaining_usd"] == 0.5
    assert result["unresolved_reservations"] == result["stale_reservations"] == 1
    assert result["stale"]
    assert result["cloud_calls"] == "DISABLED_IN_DOCTOR"
    assert result["consistency"] == "UNLOCKED_SNAPSHOT"


@pytest.mark.parametrize("budget", ["nan", "inf", "-1", "bad"])
def test_invalid_budget_has_no_remaining_allowance(budget):
    result = ledger_report([], OPENROUTER_BUDGET_USD=budget)
    assert result["status"] == "INVALID_BUDGET"
    assert result["remaining_usd"] is None


@pytest.mark.parametrize(
    "row",
    [
        {"cost_usd": "nan"},
        {"cost_usd": "bad"},
        [],
        {"status": "reserved", "request_id": [], "cost_usd": 1},
    ],
)
def test_corrupt_ledger_does_not_expose_row_or_assume_budget(row):
    result = ledger_report([row])
    assert result["status"] == "CORRUPT"
    assert result["remaining_usd"] is None


def test_exhausted_budget_and_rejected_reservation():
    result = ledger_report(
        [
            {"request_id": "r", "status": "reserved", "cost_usd": 3, "t": 1},
            {"request_id": "r", "status": "rejected", "cost_usd": -3, "t": 2},
            {"cost_usd": 6},
        ],
        OPENROUTER_BUDGET_USD="5",
    )
    assert result["status"] == "EXHAUSTED"
    assert result["remaining_usd"] == 0
    assert result["unresolved_reservations"] == 0


def test_zero_byte_model_file_is_incomplete(tmp_path):
    model = tmp_path / "models/whisper/large-v3-turbo"
    model.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "vocabulary.json"):
        (model / name).write_text("{}")
    (model / "model.bin").touch()
    probes = fake_probes(environ={"CONTEXTVOICE_DATA": str(tmp_path)}, stat=doctor._stat)
    report = doctor.collect_report(probes, runtime=False)
    assert report["models"]["whisper_large_v3_turbo"]["missing_files"] == ["model.bin"]


def test_cli_json_is_parseable_with_missing_runtime(monkeypatch, capsys):
    instance = fake_probes()
    monkeypatch.setattr(doctor, "Probes", lambda: instance)
    assert doctor.main(["--json", "--metadata-only"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["mode"] == "METADATA_ONLY"


def test_inaccessible_disk_and_ledger_are_isolated():
    def denied(*args):
        raise PermissionError("Do not log this path or environment")

    result = doctor.collect_report(fake_probes(stat=denied, disk_free=denied), runtime=False)
    assert result["storage"]["data"]["disk_error_type"] == "PermissionError"
    assert result["budget"]["status"] == "UNREADABLE"
