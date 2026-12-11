"""Isolated D: fixtures; all audio is the existing silent main fixture."""

import json
import shutil
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

from contextvoice.config_paths import default_data_root
from contextvoice.eval import load_manifest


@pytest.fixture
def review_root():
    parent = default_data_root() / "runs/review-eval-data2/test-tmp"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        root = Path(directory)
        fixtures = Path(__file__).resolve().parents[1] / "eval" / "fixtures"
        shutil.copytree(fixtures, root, dirs_exist_ok=True)
        (root / "audio").mkdir()
        for number in range(1, 4):
            with wave.open(str(root / "audio" / f"fixture-{number}.wav"), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16_000)
                audio.writeframes(b"\x00\x00" * 4_000)
        yield root


@pytest.fixture
def manifest_rows(review_root):
    return [json.loads(line) for line in (review_root / "manifest.jsonl").read_text().splitlines()]


@pytest.fixture
def dataset_factory(review_root, manifest_rows):
    def build(rows=None, **selection):
        path = review_root / "manifest.jsonl"
        path.write_text(
            "\n".join(json.dumps(row) for row in (manifest_rows if rows is None else rows)) + "\n",
            encoding="utf-8",
        )
        return load_manifest(path, **selection)

    return build


@pytest.fixture
def silent_loader():
    def load(path):
        return np.zeros(4_000, dtype=np.float32), 0.25

    return load
