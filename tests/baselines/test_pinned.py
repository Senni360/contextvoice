"""Producer pinning verifies real source bytes and requested model/settings."""

import json
import zipfile
from pathlib import Path

import pytest
from baselines_harness import RealStages, RunConfig, file_digest
from baselines_pinned import PinnedProducerStages


def make_source(tmp_path):
    project = Path(__file__).resolve().parents[2]
    native = project / "src/contextvoice"
    files = [native / name for name in ("types.py", "config.py", "util.py")]
    for package in ("asr", "phonetics"):
        files.extend(sorted((native / package).rglob("*.py")))
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for source in files:
            handle.write(source, source.relative_to(project).as_posix())
    stages = RealStages(RunConfig())
    protocol = tmp_path / "protocol.json"
    value = {
        "source_archive_sha256": file_digest(archive),
        "identities": {s: stages.identity(s) for s in ("asr", "phones")},
    }
    protocol.write_text(json.dumps(value), encoding="utf-8")
    return archive, protocol, value


def test_pinned_source_matches_both_native_identities_and_is_lazy(tmp_path):
    archive, protocol, value = make_source(tmp_path)
    producer = PinnedProducerStages(RunConfig(), archive, protocol, tmp_path / "producer")
    assert producer.engines == {}
    assert producer.identity("asr") == value["identities"]["asr"]
    assert producer.identity("phones") == value["identities"]["phones"]
    with pytest.raises(ValueError, match="model/settings/dependencies differ"):
        PinnedProducerStages(RunConfig(model="different"), archive, protocol, tmp_path / "changed")


def test_pinned_source_rejects_false_fingerprint_and_unsafe_member(tmp_path):
    archive, protocol, value = make_source(tmp_path)
    value["identities"]["asr"]["implementation"] = "0" * 64
    protocol.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="source fingerprint mismatch"):
        PinnedProducerStages(RunConfig(), archive, protocol, tmp_path / "wrong")
    with zipfile.ZipFile(archive, "a") as handle:
        handle.writestr("../escape.py", "raise RuntimeError")
    value["source_archive_sha256"] = file_digest(archive)
    protocol.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="unsafe pinned source"):
        PinnedProducerStages(RunConfig(), archive, protocol, tmp_path / "unsafe")
