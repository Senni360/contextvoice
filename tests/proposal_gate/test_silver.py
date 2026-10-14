"""Independent-family silver diagnostics; no user-gold claims."""
import importlib
from pathlib import Path

import pytest


@pytest.fixture
def silver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("proposal_gate_silver")


def source(family, text="rename useState", **kwargs):
    return {"id": "one", "arm": family, "engine_family": family, "text": text,
            "status": "ok", "hints": False, "reference_vote": True, **kwargs}


def clip(**kwargs):
    return {"id": "one", "language": "en", "original_text": "please rename useState", **kwargs}


def test_excludes_scored_family_and_upstream(silver):
    rows = [source("scored"), source("upstream"), source("independent")]
    assert silver.independent_reference(rows, {"scored", "upstream"}, ["useState"], clip()) is None
    rows.append(source("other"))
    reference = silver.independent_reference(rows, {"scored", "upstream"}, ["useState"], clip())
    assert reference["families"] == ["independent", "other"]
    assert reference["targets"] == ["useState"]


def test_app_hinted_and_duplicate_family_never_supply_independence(silver):
    rows = [source("app"), source("one"), source("one", arm="one-variant"),
            source("hinted", hints=True), source("derived", reference_vote=False)]
    assert silver.independent_reference(rows, set(), ["useState"], clip()) is None


def test_family_conflicts_and_nonmajority_abstain(silver):
    rows = [source("a"), source("a", "rename another", arm="a-other"), source("b")]
    assert silver.independent_reference(rows, set(), [], clip()) is None
    rows = [source("a"), source("b"), source("c", "different"), source("d", "different")]
    assert silver.independent_reference(rows, set(), [], clip()) is None


def test_english_forced_sources_do_not_vote_on_dutch_clips(silver):
    item = {"id": "one", "language": "nl", "original_text": "ik wil graag dit veranderen"}
    rows = [
        source("a", metadata={"language_hint": "en"}),
        source("b", metadata={"language_hint": "en"}),
    ]
    assert silver.independent_reference(rows, set(), ["useState"], item) is None
    rows.extend([source("c"), source("d")])
    reference = silver.independent_reference(rows, set(), ["useState"], item)
    assert reference["families"] == ["c", "d"]


def test_target_spelling_requires_two_independent_literal_votes(silver):
    rows = [source("a", "rename useState"), source("b", "Rename usestate")]
    reference = silver.independent_reference(rows, set(), ["useState"], clip())
    assert reference is not None
    assert reference["targets"] == []


def test_failures_and_language_strata_preserved(silver):
    source_rows = [source("a"), source("b"), source("scored")]
    output = {"id": "one", "arm": "gated", "engine_family": "scored",
              "reference_exclude_families": ["scored", "app"], "text": "ignored fallback",
              "status": "failed", "split": "dev", "language_stratum": "nl"}
    scored, summary = silver.score([{"id": "one"}], source_rows, [output], lambda item: ["useState"])
    assert len(scored) == 1
    counts = summary["arms"]["gated"][0]
    assert counts["language"] == "nl"
    assert counts["scored_failures"] == 1
    assert counts["target_count"] == 1
    assert counts["target_hits"] == 0
    assert counts["wer"] == 1
    assert summary["genuine_wrong_changes"] is None
