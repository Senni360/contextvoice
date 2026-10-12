"""Materialise tiny silent WAV fixtures on D:; never interpret this as ASR quality."""

from __future__ import annotations

import argparse
import shutil
import wave
from pathlib import Path


def build_fixture(root: str | Path) -> Path:
    root = Path(root)
    (root / "audio").mkdir(parents=True, exist_ok=True)
    (root / "contexts").mkdir(parents=True, exist_ok=True)
    fixtures = Path(__file__).resolve().parents[1] / "tests" / "eval" / "fixtures"
    shutil.copyfile(fixtures / "manifest.jsonl", root / "manifest.jsonl")
    shutil.copyfile(fixtures / "contexts" / "fixture.json", root / "contexts" / "fixture.json")
    for number in range(1, 4):
        with wave.open(str(root / "audio" / f"fixture-{number}.wav"), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(16_000)
            output.writeframes(b"\x00\x00" * 4_000)
    return root / "manifest.jsonl"


def fixture_pipeline(utterance, context):
    """Scripted text adapter for runner validation; makes no model calls."""
    outputs = {
        "fixture-1": "rename useState in AuthProvider.tsx",
        "fixture-2": "keep useStateful Redux",
        "fixture-3": "call parseUrl",
    }
    return outputs[utterance.id]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=r"D:\contextvoice-data\datasets\eval-fixture")
    print(build_fixture(parser.parse_args().root))
