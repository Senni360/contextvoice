"""Validate the shipped false-insertion control set and its reproducibility."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONTROLS = ROOT / "data" / "controls" / "dictation_controls.jsonl"
KINDS = {"plain", "near-miss", "correct-term", "mixed", "dutch-mixed"}


def _load_builder():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "build_dictation_controls", ROOT / "scripts" / "build_dictation_controls.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def rows():
    return [json.loads(line) for line in CONTROLS.read_text(encoding="utf-8").splitlines() if line]


def test_size_and_kind_balance(rows):
    assert len(rows) >= 600
    counts = Counter(r["kind"] for r in rows)
    assert set(counts) == KINDS
    for kind in ("plain", "near-miss", "correct-term", "mixed"):
        assert counts[kind] >= 100, counts
    assert 55 <= counts["dutch-mixed"] <= 70
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["text"] for r in rows}) == len(rows)
    assert [r["id"] for r in rows] == [f"dc-{i:04d}" for i in range(1, len(rows) + 1)]


def test_schema_and_annotations(rows):
    builder = _load_builder()
    for r in rows:
        assert set(r) == {"id", "text", "kind", "traps", "terms"}
        assert r["kind"] in KINDS
        words = builder.tokens(r["text"])
        assert 8 <= len(words) <= 60, (r["id"], len(words))
        for trap in r["traps"]:
            assert set(trap) == {"span", "must_stay", "tempting"}
            assert trap["must_stay"] == trap["span"]
            assert trap["tempting"] != trap["span"]
            hits = builder.find_span_ranges(words, builder.tokens(trap["span"]))
            assert len(hits) == 1, (r["id"], trap["span"], len(hits))
        occupied = set()
        for trap in r["traps"]:
            occupied.update(builder.find_span_ranges(words, builder.tokens(trap["span"]))[0])
        for term in r["terms"]:
            assert term in r["text"], (r["id"], term)
            for hit in builder.find_span_ranges(words, builder.tokens(term)):
                assert not set(hit) & occupied, (r["id"], term)


def test_kind_invariants(rows):
    builder = _load_builder()
    for r in rows:
        if r["kind"] == "plain":
            assert r["traps"] == [] and r["terms"] == []
            low = {w.lower() for w in builder.tokens(r["text"])}
            assert not low & builder.BRAND_TOKENS, r["id"]
        if r["kind"] == "near-miss":
            assert r["traps"] and r["terms"] == []
        if r["kind"] == "correct-term":
            assert r["terms"] and r["traps"] == []
        if r["kind"] == "mixed":
            assert r["terms"] and r["traps"]
    # The Dutch block keeps multi-trap items, term-only items and plain-Dutch negatives.
    dutch = [r for r in rows if r["kind"] == "dutch-mixed"]
    assert any(len(r["traps"]) >= 2 for r in dutch)
    assert any(r["terms"] and not r["traps"] for r in dutch)
    assert any(r["traps"] == [] and r["terms"] == [] for r in dutch)


def test_common_traps_are_present(rows):
    spans = Counter(t["span"] for r in rows for t in r["traps"])
    for span in ("react", "rust", "swift", "cursor", "cloud", "go back", "node", "roest", "map"):
        assert spans[span] >= 1, span
    terms = Counter(t for r in rows for t in r["terms"])
    for term in ("useState", "useEffect", "AuthProvider", "Postgres", "Docker"):
        assert terms[term] >= 1, term


def test_builder_reproduces_file(rows):
    builder = _load_builder()
    items = builder.build()
    builder.validate(items)
    payload = (
        "\n".join(
            json.dumps(
                {k: it[k] for k in ("id", "text", "kind", "traps", "terms")}, ensure_ascii=False
            )
            for it in items
        )
        + "\n"
    )
    assert payload == CONTROLS.read_text(encoding="utf-8")
