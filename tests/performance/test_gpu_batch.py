"""CUDA episode control flow verified without inference, downloads or a GPU."""

import importlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("timeout", [False, True])
@pytest.mark.parametrize("probe_contended", [False, True])
def test_single_episode_writes_marker_after_children_exit(
    tmp_path, monkeypatch, timeout, probe_contended
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    batch = importlib.import_module("performance_gpu_batch")
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    (tmp_path / "gpu-authorized.json").write_text("{}")
    monkeypatch.setattr("sys.argv", ["batch", "--seconds", "60"])
    events = []

    @contextmanager
    def lock(**kwargs):
        if events and probe_contended:
            from filelock import Timeout

            raise Timeout("shared-gpu")
        events.append("lock")
        yield
        events.append("unlock")

    def run(command, **kwargs):
        assert events[:2] == ["lock", "unlock"]
        assert kwargs["timeout"] <= 60
        assert not (tmp_path / "gpu-complete.json").exists()
        assert "performance_run.py" in command[1]
        assert command[2] == "--output"
        assert "--device" in command and "cuda" in command
        output = Path(command[command.index("--output") + 1])
        output.write_text(
            json.dumps(
                {
                    "status": "completed",
                    "records": [],
                    "release": {"loaded": False},
                    "worker_closed": True,
                }
            )
        )
        events.append("child_exited")
        if timeout:
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("contextvoice.util.gpu_lock", lock)
    monkeypatch.setattr(batch.subprocess, "run", run)
    assert batch.main() == (1 if timeout else 0)
    marker = json.loads((tmp_path / "gpu-complete.json").read_text())
    assert marker["status"] == ("partial" if timeout else "complete")
    assert marker["gpu_released"]
    assert marker["shared_lock_available_at_probe"] is (not probe_contended)
    assert marker["native_release_verified"] is (not timeout)
    assert len(marker["runs"]) == (1 if timeout else 6)
    if timeout:
        report = json.loads((tmp_path / "whisper-app-pipeline-dev12.json").read_text())
        assert report["native_release_verified"] is False
        assert report["status"] == "timed_out"
    with pytest.raises(SystemExit):
        batch.main()
