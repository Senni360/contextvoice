"""Regression evidence for the existing verifier's narrow portability contract."""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))
audit = importlib.import_module("provenance_portability")
models = importlib.import_module("resolve_model_compare")


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    repo = tmp_path / "checkout"
    repo.mkdir()
    source = repo / "validator.py"
    source.write_bytes(b"policy = 0.5\r\n")
    data = tmp_path / "manifest.json"
    data.write_bytes(b'{"seed":42}\n')
    original = "C:/Users/senni/contextvoice-wt/resolver-controls/validator.py"
    output = tmp_path / "frozen"
    output.mkdir()

    def write(name, value):
        path = output / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return models.digest(path)

    config = {"numeric_policy": 0.5}
    write("config.json", config)
    heldout = [f"test-{i}" for i in range(69)]
    dev_hash = write(
        "dev-report.json",
        {"selected_ids": list(range(56)), "rows_sha256": write("dev-rows.jsonl", [])},
    )
    write(
        "test-report.json", {"selected_ids": heldout, "rows_sha256": write("test-rows.jsonl", [])}
    )
    write(
        "freeze.json",
        {
            "source_hashes": {
                original: models.source_digest(source),
                str(data): models.digest(data),
            },
            "config": config,
            "heldout_ids": heldout,
            "system_prompt_sha256": hashlib.sha256(models.CHOICE_NOTE.encode()).hexdigest(),
            "dev_report_sha256": dev_hash,
        },
    )
    monkeypatch.setattr(models, "REPO", repo)
    return output, source, data


def test_existing_verifier_accepts_python_crlf_and_remaps_checkout(frozen):
    output, source, _ = frozen
    original = audit.file_hash(output / "freeze.json")
    models.verify_frozen(output)
    assert models.digest(source) != models.source_digest(source)
    assert audit.file_hash(output / "freeze.json") == original


@pytest.mark.parametrize("replacement", [b"policy = 0.15\r\n", b"policy = 0.5 \r\n"])
def test_existing_verifier_rejects_numeric_or_whitespace_drift(frozen, replacement):
    output, source, _ = frozen
    source.write_bytes(replacement)
    with pytest.raises(ValueError, match="frozen source changed"):
        models.verify_frozen(output)


def test_existing_verifier_keeps_json_byte_exact(frozen):
    output, _, data = frozen
    data.write_bytes(data.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="frozen source changed"):
        models.verify_frozen(output)


@pytest.mark.parametrize(
    "suffix,raw,expected",
    [
        (".py", b"x=1\n", "raw_match"),
        (".py", b"x=1\r\n", "lf_equivalent"),
        (".json", b"x=1\r\n", "source_changed"),
        (".py", b"x=2\r\n", "source_changed"),
        (".py", b"x=1\r", "source_changed"),
    ],
)
def test_classification_is_narrow(tmp_path, suffix, raw, expected):
    path = tmp_path / f"source{suffix}"
    path.write_bytes(raw)
    assert audit.classification(path, audit.digest(b"x=1\n")) == expected


def test_source_prefix_remap_does_not_remap_external_data(tmp_path):
    original = "C:\\Users\\senni\\contextvoice-wt\\resolver-controls\\src\\policy.py"
    assert audit.source_path(original, tmp_path) == (tmp_path / "src/policy.py").resolve()
    data = "D:/contextvoice-data/datasets/manifest.jsonl"
    assert audit.source_path(data, tmp_path) == Path(data)


def test_source_prefix_remap_rejects_escape(tmp_path):
    with pytest.raises(ValueError, match="escapes checkout"):
        audit.source_path("C:/contextvoice-wt/resolver-controls/../other.py", tmp_path)


def test_output_rejects_existing_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUTPUT_ROOT", tmp_path)
    child = tmp_path / "already-exists"
    child.mkdir()
    with pytest.raises(FileExistsError):
        audit.fresh_output(child)


def test_output_rejects_outside_namespace(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "OUTPUT_ROOT", tmp_path / "owned")
    with pytest.raises(ValueError, match="new child"):
        audit.fresh_output(tmp_path / "other")
