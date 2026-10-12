"""Run dependency-free Node checks through the team's scoped offline pytest command."""

import shutil
import subprocess
from pathlib import Path


def test_browser_audio_and_protocol_contracts():
    node = shutil.which("node")
    assert node, "Node is required for the vanilla console's offline checks"
    root = Path(__file__).resolve().parents[2]
    files = sorted(Path(__file__).parent.glob("*.test.mjs"))
    completed = subprocess.run(
        [node, "--test", *map(str, files)],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
