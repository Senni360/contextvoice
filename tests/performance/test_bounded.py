import importlib
from pathlib import Path

import pytest


def test_wrapper_never_mutates_existing_result(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    bounded = importlib.import_module("performance_bounded")
    report = tmp_path / "existing.json"
    report.write_text('{"status":"completed"}')
    monkeypatch.setattr(bounded, "output_path", Path)
    monkeypatch.setattr(
        bounded.sys, "argv", ["performance_bounded.py", "--", "--output", str(report)]
    )
    with pytest.raises(SystemExit, match="2"):
        bounded.main()
    assert report.read_text() == '{"status":"completed"}'
