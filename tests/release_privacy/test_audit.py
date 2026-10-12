"""Independent synthetic scanner fixtures; no secrets or external services."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "release_privacy", Path(__file__).parents[2] / "scripts/release_privacy.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".env.local",
        "nested/prod.env",
        "models/model.bin",
        "runs/request.json",
        "private_clips/clip.txt",
        ".cache/entry",
        "clip.wav",
        "weights.onnx",
        "credentials.json",
    ],
)
def test_sensitive_paths_rejected_without_content(path):
    assert bool(audit.path_rules(path))


def test_redacted_diagnostics_and_entropy_boundary():
    synthetic = "sk-" + "Ab3xY7zQ9mN2pL4rT6vW8sD0"
    findings, _ = audit.scan_text("source.py", synthetic.encode())
    assert len(findings) == 1
    assert synthetic not in json.dumps(findings), "scanner echoed a synthetic credential"
    assert findings[0]["line"] == 1
    _, fixtures = audit.scan_text("ordinary.py", b'password="aaaaaaaaaaaaaaaaaaaaaaaaaaaa"')
    assert not fixtures
    findings, _ = audit.scan_text("ordinary.py", b'checksum="Ab3xY7zQ9mN2pL4rT6vW8sD0"')
    assert not findings
    payload = ("api_key=" + json.dumps(synthetic.removeprefix("sk-"))).encode()
    findings, _ = audit.scan_text("source.py", payload)
    assert bool(findings)


def test_fixture_exception_is_exact_path_rule_and_value(monkeypatch):
    synthetic = "sk-" + "Ab3xY7zQ9mN2pL4rT6vW8sD0"
    digest = hashlib.sha256(synthetic.encode()).hexdigest()
    monkeypatch.setattr(audit, "FIXTURES", {("fixture.py", "token-pattern", digest): "synthetic"})
    findings, fixtures = audit.scan_text("fixture.py", synthetic.encode())
    assert not findings and len(fixtures) == 1
    findings, _ = audit.scan_text("production.py", synthetic.encode())
    assert len(findings) == 1
    findings, _ = audit.scan_text("fixture.py", (synthetic + "9").encode())
    assert len(findings) == 1


def test_env_and_oversize_blobs_are_never_read(monkeypatch, tmp_path):
    monkeypatch.setattr(
        audit,
        "snapshots",
        lambda root: {
            "index": [
                (".env", "env-oid", "100644", 10),
                ("large.txt", "large-oid", "100644", audit.MAX_FILE_BYTES + 1),
            ]
        },
    )

    def git(root, *args, **kwargs):
        assert args == ("rev-parse", "HEAD"), "forbidden blob read attempted"
        return b"revision"

    monkeypatch.setattr(audit, "git", git)
    report = audit.audit_git(tmp_path)
    assert report["snapshots"]["index"]["scanned"] == 0
    assert len(report["snapshots"]["index"]["findings"]) == 2
