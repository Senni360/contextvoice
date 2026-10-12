"""Independent coding DEV with matched vocabulary and frozen negative constraints."""

import json
import runpy
from pathlib import Path

import pytest

from contextvoice.fusion.calibration import byte_digest
from contextvoice.types import ContextBundle, Term

API = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/fusion_acoustic_cohort.py"))


def test_controls_negative_constraints_override_a_large_recovery_gain():
    base = {
        "false_terms": 0,
        "negative_false_terms": 0,
        "negative_inserted_utterances": 0,
        "word_errors": 3,
    }
    for key, value in base.items():
        assert not API["constraints_pass"](dict(base, **{key: value + 1}), base, base)
    assert API["constraints_pass"](base, base, base)
    trials = [
        {"controls_constraints_pass": False, "objective": {"utility": 20, "word_errors": 1}},
        {"controls_constraints_pass": True, "objective": {"utility": 0, "word_errors": 3}},
    ]
    assert API["choose"](trials, {"word_errors": 3}) == 1
    assert API["choose"](trials[:1], {"word_errors": 3}) is None
    assert API["choose"]([trials[1]] * 80, {"word_errors": 3}) == 0


def test_all30_pilot_exclusion_catches_written_or_spoken_across_splits(tmp_path):
    rows = [
        {
            "id": f"pilot-{i}",
            "text": f"Written {i}",
            "spoken": f"spoken {i}",
            "split": "test" if i % 2 else "dev",
        }
        for i in range(30)
    ]
    path = tmp_path / "pilot.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows))
    excluded = API["exclusion_manifest"](path)
    for record in [
        {"id": "new", "manifest": {"text": " WRITTEN  29 ", "spoken": "unseen"}},
        {"id": "new", "manifest": {"text": "unseen", "spoken": " SPOKEN  0 "}},
    ]:
        with pytest.raises(ValueError, match="ALL30 pilot"):
            API["reject_pilot"]([record], excluded)
    rows.pop()
    path.write_text("\n".join(json.dumps(row) for row in rows))
    with pytest.raises(ValueError, match="all 30"):
        API["exclusion_manifest"](path)


def test_namespaces_preserve_each_cohorts_independent_vocabulary():
    records = [{"id": "clip", "manifest": {"context_id": "project", "target_terms": ["Alpha"]}}]
    ctx = ContextBundle([Term("Alpha", ["alpha"])])
    renamed, contexts = API["namespaced"](records, {"project": ctx}, "coding")
    assert renamed[0]["manifest"]["context_id"] == "coding/project"
    assert contexts["coding/project"] is ctx
    assert records[0]["manifest"]["context_id"] == "project"


def test_conditional_gains_use_only_the_same_available_context_vocabulary():
    records = [
        {
            "id": "p",
            "manifest": {
                "context_id": "project",
                "text": "Alpha Beta",
                "target_terms": ["Alpha", "Beta"],
            },
        }
    ]
    contexts = {"project": ContextBundle([Term("Alpha", ["alpha"])])}
    baseline = [{"id": "p", "text": "alpha Beta"}]
    full = [{"id": "p", "text": "Alpha Beta"}]
    assert API["conditional_metrics"](baseline, records, contexts) == {
        "target_hits": 0,
        "target_count": 1,
        "term_acc": 0,
    }
    assert API["conditional_metrics"](full, records, contexts) == {
        "target_hits": 1,
        "target_count": 1,
        "term_acc": 1,
    }
    assert full[0]["targets_available_in_context"] == ["Alpha"]
    with pytest.raises(AssertionError, match="matched audio order"):
        API["conditional_metrics"]([{"id": "other", "text": "Alpha"}], records, contexts)


def test_coding_reader_rejects_partial_selection_marker_without_touching_models(tmp_path):
    marker = tmp_path / "ready.json"
    marker.write_text(json.dumps({"status": "running", "split": "dev", "clips": 64}))
    with pytest.raises(ValueError, match="complete 64"):
        API["coding_bundle"](marker, tmp_path / "cache", "dev", tmp_path / "snapshot")
    marker.write_text(json.dumps({"status": "complete", "split": "dev", "clips": 63}))
    with pytest.raises(ValueError, match="complete 64"):
        API["coding_bundle"](marker, tmp_path / "cache", "dev", tmp_path / "snapshot")


def test_complete_coding_export_derives_split_and_reads_frozen_sampler_policy(tmp_path):
    make_bundle = runpy.run_path(str(Path(__file__).with_name("test_acoustic_calibration.py")))[
        "make_bundle"
    ]

    ready, cache, row, source = make_bundle(tmp_path)
    marker = json.loads(ready.read_text())
    dataset = Path(marker["manifest"]).parent
    (dataset / "contexts/other.json").write_bytes((dataset / "contexts/project.json").read_bytes())
    original = json.loads((dataset / "manifest.jsonl").read_text())
    items, rows = [], []
    for index in range(64):
        identifier = f"coding-{index}"
        context_id = "project" if index % 2 else "other"
        items.append(
            dict(
                original,
                id=identifier,
                split="dev",
                context_id=context_id,
                speaker="voice-a" if index % 2 else "voice-b",
            )
        )
        rows.append(dict(row, id=identifier, split="dev", variant="acoustics"))
    (dataset / "manifest.jsonl").write_text("\n".join(json.dumps(item) for item in items))
    source.write_text("\n".join(json.dumps(item) for item in rows))
    policy = {"count": 64, "seed": 42, "selected_ids": [item["id"] for item in items]}
    (dataset / "cohort-policy.json").write_text(json.dumps(policy))
    marker = {
        "status": "complete",
        "clips": 64,
        "manifest": str(dataset / "manifest.jsonl"),
        "source": str(source),
        "source_variant": "acoustics",
    }
    ready.write_text(json.dumps(marker))
    records, contexts, provenance = API["coding_bundle"](ready, cache, "dev", tmp_path / "snapshot")
    assert len(records) == 64 and len(contexts) == 2
    assert provenance["selection_provenance"]["seed"] == 42
    assert len(provenance["distribution"]["speakers"]) == 2
    marker["manifest_sha256"] = "wrong"
    ready.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="checksum mismatch"):
        API["coding_bundle"](ready, cache, "dev", tmp_path / "bad-snapshot")


def test_unseen_test_repository_requires_preexisting_frozen_vocabulary(tmp_path):
    directory = tmp_path / "contexts"
    directory.mkdir()
    content = b'{"terms": []}'
    (directory / "dev.json").write_bytes(content)
    (directory / "test.json").write_bytes(content)
    source = {
        "frozen_at": "2026-10-12T15:00:00+00:00",
        "asset_sha256": {
            "contexts/dev.json": byte_digest(content),
            "contexts/test.json": byte_digest(content),
        },
    }
    (tmp_path / "freeze.json").write_text(json.dumps(source))
    catalog = API["pin_catalog"](directory, "2026-10-12T17:00:00+00:00")
    original = {"coding_provenance": {"context_sha256": {"dev": byte_digest(content)}}}
    unseen = {"context_sha256": {"test": byte_digest(content)}}
    with pytest.raises(ValueError, match="fixed frozen catalog"):
        API["validate_test_contexts"](unseen, original)
    API["validate_test_contexts"](unseen, dict(original, context_catalog=catalog))
    (directory / "test.json").write_bytes(b'{"terms": ["changed vocabulary"]}')
    with pytest.raises(ValueError, match="pre-existing source freeze"):
        API["pin_catalog"](directory, "2026-10-12T17:00:00+00:00")
    with pytest.raises(ValueError, match="predate numeric DEV freeze"):
        API["pin_catalog"](directory, "2026-10-12T14:00:00+00:00")
