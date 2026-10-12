"""Resident-only extension has a hard process bound and always publishes release."""

import importlib
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("timeout", [False, True])
def test_resident_extension_bounds_children_and_preserves_failed_release(
    tmp_path, monkeypatch, timeout
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    extension = importlib.import_module("performance_resident_extension")
    monkeypatch.setattr(extension, "ROOT", tmp_path)
    (tmp_path / "resident-extension-authorized.json").write_text(
        json.dumps(
            {"absolute_deadline_utc": (datetime.now(UTC) + timedelta(seconds=150)).isoformat()}
        )
    )

    def run(command, **kwargs):
        assert kwargs["timeout"] <= 120
        assert command[command.index("--lifetime") + 1] == "session"
        assert command[command.index("--transport") + 1] == "pipeline"
        assert not (tmp_path / "gpu-complete.json").exists()
        path = Path(command[command.index("--output") + 1])
        path.write_text(
            json.dumps(
                {
                    "status": "running" if timeout else "completed",
                    "records": [],
                    "worker_closed": not timeout,
                    "release": None if timeout else {"loaded": False},
                }
            )
        )
        if timeout:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(extension.subprocess, "run", run)
    assert extension.main() == (1 if timeout else 0)
    marker = json.loads((tmp_path / "gpu-complete.json").read_text())
    assert marker["resident_extension_complete"]
    assert marker["gpu_released"]
    assert marker["native_release_verified"] is (not timeout)
    with pytest.raises(FileExistsError):
        extension.main()
