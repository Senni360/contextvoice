"""The public developer vocabulary artifact stays valid, unique and reproducible.

These tests are offline and read only files inside the repository.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts"
ARTIFACT = REPO / "data" / "lexicon" / "dev_terms.jsonl"
PARTS = REPO / "data" / "lexicon" / "parts"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load("d_vocab_build", SCRIPTS / "d_vocab_build.py")


@pytest.fixture(scope="module")
def validator():
    return _load("validate_dev_terms", SCRIPTS / "validate_dev_terms.py")


def test_artifact_exists_and_is_jsonl():
    assert ARTIFACT.is_file()
    lines = [line for line in ARTIFACT.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) >= 4000
    for line in lines[:200]:
        json.loads(line)


def test_artifact_is_clean(validator):
    summary, problems = validator.validate(ARTIFACT)
    assert problems == []
    assert summary["terms"] >= 4000
    assert summary["terms_with_misheard"] >= int(summary["terms"] * 0.7)
    assert summary["categories"] >= 20


def test_parts_are_the_only_source(builder, tmp_path):
    parts = sorted(PARTS.glob("*.src"))
    assert len(parts) >= 15
    entries, _ = builder.build(PARTS)
    committed = [
        json.loads(line)
        for line in ARTIFACT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert entries == committed


def test_spoken_forms_never_empty(builder):
    entries, _ = builder.build(PARTS)
    assert all(entry["spoken"] for entry in entries)
    assert all(len(entry["misheard"]) <= 4 for entry in entries)


def test_mishearings_are_not_spoken_forms(builder):
    entries, _ = builder.build(PARTS)
    for entry in entries:
        spoken = {form.casefold() for form in entry["spoken"]}
        for variant in entry["misheard"]:
            assert variant.casefold() not in spoken
            assert variant.casefold() != entry["term"].casefold()
