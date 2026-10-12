"""Protect scoring denominators, inventory binding, and immutable source reads."""

import copy
import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("report_visuals", ROOT / "scripts/report_visuals.py")
visuals = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(visuals)


@pytest.fixture
def sample():
    source = {
        "text": "Use fooBar.",
        "target_terms": ["fooBar"],
        "context_id": "repo",
        "split": "test",
    }
    row = {
        "id": "one",
        "reference": source["text"],
        "target_terms": source["target_terms"],
        "context_id": "repo",
        "split": "test",
        "status": "ok",
        "error": None,
        "hypothesis": "Use foo bar. noise noise",
        "context_terms": ["noise"],
        "metrics": {
            "target_hits": 0,
            "target_count": 1,
            "term_fa": 1,
            "word_errors": 4,
            "reference_words": 2,
        },
    }
    return row, {"one": source}, {"repo": ["noise"]}


def test_absent_context_target_stays_in_denominator_and_false_repetitions_count_once(sample):
    row, manifest, contexts = sample
    totals, false = visuals.score_rows([row], manifest, contexts)
    assert totals["target_count"] == 1
    assert totals["target_hits"] == 0
    assert totals["reference_words"] == 2
    assert false == {"one": {"noise"}}
    assert totals["word_errors"] / totals["reference_words"] == 2


@pytest.mark.parametrize("change", ["inventory", "reference", "targets", "failed", "metric"])
def test_rejects_mismatched_or_incomplete_scoring_evidence(sample, change):
    row, manifest, contexts = copy.deepcopy(sample)
    if change == "inventory":
        contexts["repo"] = ["unrelated"]
    elif change == "reference":
        row["reference"] = "Changed reference."
    elif change == "targets":
        row["target_terms"] = []
    elif change == "failed":
        row["status"] = "failed"
    else:
        row["metrics"]["target_count"] = 0
    with pytest.raises(ValueError):
        visuals.score_rows([row], manifest, contexts)


def test_duplicate_ids_cannot_silently_overwrite():
    with pytest.raises(ValueError, match="Duplicate"):
        visuals.keyed([{"id": "same"}, {"id": "same"}])


def test_source_changes_rejected_before_output(tmp_path):
    path = tmp_path / "source.json"
    path.write_text('{"value":1}')
    sources = visuals.Sources()
    assert sources.read(path) == {"value": 1}
    path.write_text('{"value":2}')
    with pytest.raises(ValueError, match="changed"):
        sources.read(path)
    with pytest.raises(ValueError, match="differs"):
        sources.verify()


def test_percentiles_use_actual_samples_not_aggregated_stage_percentiles():
    assert visuals.percentile([0, 100, 200, 300], 0.95) == pytest.approx(285)
    assert visuals.percentile([12], 0.95) == 12
    for values in ([], [float("nan")], [float("inf")], [-1]):
        with pytest.raises(ValueError):
            visuals.percentile(values, 0.95)


def test_pinned_full_cohort_metrics_and_source_integrity():
    data = json.loads((ROOT / "docs/results/figures/report-data.json").read_text())
    visuals.verify_pins(data["sources_sha256"])
    for view, hits, errors, new_terms in (("standin", 129, 636, 10), ("production", 52, 765, 4)):
        variants = data["views"][view]["variants"]
        assert {r["n"] for r in variants.values()} == {171}
        assert {r["target_count"] for r in variants.values()} == {234}
        assert {r["reference_words"] for r in variants.values()} == {1603}
        assert variants["aliases"]["target_hits"] == hits
        assert variants["aliases"]["word_errors"] == errors
        assert variants["aliases"]["new_false_terms"] == new_terms
        assert data["views"][view]["phone_dependent_text_changes"] == 0
    assert set(data["views"]["standin"]["context_counts"].values()) == {26, 100}
    assert set(data["views"]["production"]["context_counts"].values()) == {500}
    assert data["views"]["production"]["available_targets"] == 140
    assert [round(r["p95_ms"]) for r in data["latency"]] == [4466, 1035, 8529, 898]
    for row in data["latency"]:
        assert row["n"] == len(row["samples_ms"]) == 12
        assert row["p95_ms"] == visuals.percentile(row["samples_ms"], 0.95)


def test_full_offline_extraction_reproduces_pinned_snapshot():
    pinned = json.loads((ROOT / "docs/results/figures/report-data.json").read_text())
    assert visuals.extract() == pinned


def test_self_contained_artifacts_include_full_numeric_provenance(tmp_path):
    data = json.loads((ROOT / "docs/results/figures/report-data.json").read_text())
    visuals.render(data, tmp_path)
    page = (tmp_path / "report-visuals.html").read_text(encoding="utf-8")
    assert "<script" not in page
    assert "<link" not in page
    assert "<img" not in page
    assert page.count("<svg") == 3
    assert "not complete production HTTP" in page
    ids = []
    for path in tmp_path.glob("*.svg"):
        tree = ET.fromstring(path.read_text(encoding="utf-8"))
        ns = {"s": "http://www.w3.org/2000/svg"}
        assert json.loads(tree.find("s:metadata", ns).text) == data
        ids.extend(node.attrib["id"] for node in tree.iter() if "id" in node.attrib)
    assert len(ids) == len(set(ids))
