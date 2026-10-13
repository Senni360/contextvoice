from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

from contextvoice.training.data import Utterance, evaluate_text, make_examples
from contextvoice.training.hard_real import (
    digest,
    fit_hard,
    identities,
    load_hard_rows,
    partition_connected,
    replay,
    require_heldout,
    snapshot_inputs,
)
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span, Term, Transcript


def raw(split="dev"):
    context = {"terms": [{"text": "API"}], "summary": "API documentation", "snippets": []}
    return {"id": "clip", "source": "lecture", "speaker": "person", "split": split,
            "backend": "whisper", "status": "ok", "context": context,
            "context_sha256": digest(context), "audio_sha256": "audio",
            "heard_text": "Use the api", "reference": "Use the API", "target_terms": ["API"]}


def load(tmp_path, rows):
    path = tmp_path / "cache.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    inputs = snapshot_inputs([path], tmp_path / "inputs")
    return load_hard_rows(inputs, split="dev")


def test_snapshot_ignores_partial_tail_and_later_appends(tmp_path):
    path = tmp_path / "cache.jsonl"
    complete = json.dumps(raw()) + "\n"
    path.write_text(complete + '{"split":', encoding="utf-8")
    inputs = snapshot_inputs([path], tmp_path / "inputs")
    path.write_text(complete + complete, encoding="utf-8")
    rows, _ = load_hard_rows(inputs, split="dev")
    assert len(rows) == 1
    assert inputs[0]["unfinished_bytes_ignored"] == len('{"split":')
    assert rows[0].context.summary == "API documentation"
    assert rows[0].row["cohort"] == "formatting"


def test_dev_loader_does_not_access_test_reference_or_context(tmp_path):
    rows, report = load(tmp_path, [{"split": "test"}, raw()])
    assert len(rows) == 1
    assert report["skipped"] == {"other_split": 1}


def test_supplemental_controls_drop_other_cohorts_and_all_test_before_context(tmp_path):
    control = raw()
    control.update(heard_text="Use the API", cohort="negative_control", lexical_misses=[],
                   formatting_misses=[], raw_correct=["API"])
    path = tmp_path / "controls.jsonl"
    rows = [{"split": "dev", "cohort": "lexical"}, {"split": "test"}, control]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    inputs = snapshot_inputs([path], tmp_path / "inputs")
    inputs[0]["controls_only"] = True
    loaded, report = load_hard_rows(inputs, split="dev")
    assert len(loaded) == 1
    assert report["supplemental_raw_dev_controls"] == 1
    heldout, _ = load_hard_rows(inputs, split="test")
    assert heldout == []


def test_balanced_control_assignment_overrides_old_split_and_excludes_new_test_sources(tmp_path):
    admitted = raw("test")  # Historical TEST, now explicitly NEW DEV.
    admitted.update(cohort="negative_control", lexical_misses=[], formatting_misses=[],
                    raw_correct=["API"], heard_text="Use the API")
    excluded = {"source": "now-test", "split": "dev"}  # No context/reference may be accessed.
    path = tmp_path / "cache.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in (admitted, excluded)), encoding="utf-8")
    inputs = snapshot_inputs([path], tmp_path / "inputs")
    inputs[0].update(controls_only=True, dev_source_roles={"lecture": ["person"]})
    rows, report = load_hard_rows(inputs, split="dev")
    assert len(rows) == 1 and rows[0].row["split"] == "dev"
    assert report["skipped"]["outside_balanced_dev_sources"] == 1
    assert load_hard_rows(inputs, split="test")[0] == []


def test_context_and_snapshot_mutations_rejected(tmp_path):
    r = raw()
    r["context"]["summary"] = "changed"
    with pytest.raises(ValueError, match="context hash"):
        load(tmp_path, [r])
    path = tmp_path / "inputs/input-00.jsonl"
    inputs = [{"snapshot": str(path), "sha256": "wrong"}]
    with pytest.raises(ValueError, match="snapshot bytes"):
        load_hard_rows(inputs, split="dev")


def test_duplicate_clip_requires_same_frozen_inputs(tmp_path):
    a, b = raw(), raw()
    b["audio_sha256"] = "different"
    with pytest.raises(ValueError, match="different frozen"):
        load(tmp_path, [a, b])


def test_published_minor_inflection_is_not_relabelled_as_lexical(tmp_path):
    r = raw()
    r.update(heard_text="Use the APIs", cohort="minor_inflection", lexical_misses=[],
             formatting_misses=[], raw_correct=[])
    rows, report = load(tmp_path, [r])
    assert report["cohorts"] == {"minor_inflection": 1}
    assert rows[0].row["lexical_misses"] == []


def utterance(source, speaker, i=0):
    return Utterance(f"{source}:{i}", {"id": str(i), "source": source, "split": "dev",
        "text": "Use the API", "target_terms": ["API"], "cohort": "formatting",
        "lexical_misses": []}, Transcript("Use the api"), ContextBundle([Term("API")]), source, speaker)


def test_connected_partition_preserves_shared_speaker_and_all_clips():
    rows = [utterance("A", "speaker"), utterance("B", "speaker"),
            utterance("C", "other"), utterance("D", "third")]
    parts, report = partition_connected(rows)
    assert report["independent_components"] == 3
    assert len(parts["train"]) == 2
    assert sum(map(len, parts.values())) == len(rows)
    for field in ("sources", "speakers"):
        sets = [set(identities(group)[field]) for group in parts.values()]
        assert not any(a & b for i, a in enumerate(sets) for b in sets[i+1:])


def test_no_support_saves_disabled_policy_without_calibration_claim():
    rows = [utterance("A", "one"), utterance("B", "two"), utterance("C", "three")]
    model, report = fit_hard(rows)
    assert model.threshold == 1.000001
    assert report["fit_performed"] is False
    result = replay(rows, model)
    assert result["probabilities"] is None
    assert result["text_metrics"]["genuine_lexical_miss_clips"] is None
    assert result["text_metrics"]["originally_lexically_missing_targets"] is None
    assert result["text_metrics"]["all"]["trained"]["substituted_spans"] == 0


@pytest.mark.parametrize("field", ["source_group", "speaker", "key"])
def test_heldout_overlap_is_rejected_before_replay(field):
    dev = utterance("A", "one")
    test = utterance("B", "two")
    setattr(test, field, getattr(dev, field))
    with pytest.raises(ValueError, match="overlap"):
        require_heldout([test], identities([dev]))


def test_heldout_known_audio_overlap_is_rejected():
    dev, test = utterance("A", "one"), utterance("B", "two")
    dev.row["audio_sha256"] = test.row["audio_sha256"] = "same"
    with pytest.raises(ValueError, match="audio_sha256 overlap"):
        require_heldout([test], identities([dev]))


def test_opt_in_lexical_proposals_preserve_conservative_baseline():
    u = utterance("A", "one")
    u.transcript = Transcript("Use the ape eye")
    u.row.update(cohort="lexical", lexical_misses=["API"])
    def proposed(transcript, ctx):
        return RichTranscript([Span("Use the ", 0, 0), Span("ape eye", 0, 0,
            [Candidate("ape eye", .8), Candidate("API", .8, "context", ctx.terms[0])])])
    examples = make_examples([u], proposal_builder=proposed)
    assert len(examples) == 1
    assert examples[0]["label"] == 1
    assert examples[0]["lexical_recovery"] is True
    model, _ = fit_hard([u])
    result = evaluate_text([u], model, proposal_builder=proposed)
    assert result["raw"]["target_hits"] == result["conservative"]["target_hits"] == 0
    assert result["eager"]["target_hits"] == 1
    assert result["trained"]["target_hits"] == 0
    assert result["trained"]["abstained_spans"] == 1


def test_proposal_builder_cannot_change_base_text():
    u = utterance("A", "one")
    def bad(transcript, ctx):
        return RichTranscript([Span("invented", 0, 0)])
    with pytest.raises(ValueError, match="exact heard"):
        make_examples([u], proposal_builder=bad)


def test_cli_freezes_disabled_fit_before_separate_test_replay(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts/training_hard_real.py"
    entry = runpy.run_path(str(script))["main"]
    dev, heldout = raw(), raw("test")
    heldout.update(id="unseen", source="other-lecture", speaker="other-person", audio_sha256="other-audio")
    cache = tmp_path / "cache.jsonl"
    cache.write_text("".join(json.dumps(r) + "\n" for r in (dev, heldout)), encoding="utf-8")
    run = tmp_path / "fit"
    monkeypatch.setattr(sys, "argv", [str(script), "fit", "--predictions", str(cache), "--output", str(run)])
    entry()
    report = json.loads((run / "report.json").read_text())
    assert report["fit"]["fit_performed"] is False
    assert (run / "FREEZE.json").exists()
    assert report["loaded"]["skipped"] == {"other_split": 1}
    output = tmp_path / "test"
    monkeypatch.setattr(sys, "argv", [str(script), "score", "--run", str(run), "--output", str(output)])
    entry()
    scored = json.loads((output / "report.json").read_text())
    assert scored["model_sha256"] == report["model_sha256"]
    assert scored["probabilities"] is None
    assert scored["text_metrics"]["genuine_lexical_miss_clips"] is None
    (run / "model.json").write_text("changed")
    monkeypatch.setattr(sys, "argv", [str(script), "score", "--run", str(run), "--output", str(tmp_path / "bad")])
    with pytest.raises(ValueError, match="artifact changed"):
        entry()


def test_cli_repair_requires_matching_frozen_generator():
    import hashlib
    from dataclasses import asdict

    import contextvoice.fusion.suggestions as module
    from contextvoice.fusion.suggestions import SuggestionConfig
    script = Path(__file__).resolve().parents[2] / "scripts/training_hard_real.py"
    builder = runpy.run_path(str(script))["proposal_builder"]
    record = {"frozen_before_test": True, "config": asdict(SuggestionConfig()),
              "generator_sha256": hashlib.sha256(Path(module.__file__).read_text(encoding="utf-8").encode()).hexdigest()}
    propose = builder("repair", record)
    transcript = Transcript("Keep original spaces.")
    assert propose(transcript, ContextBundle()).plain() == transcript.text
    record["generator_sha256"] = "wrong"
    with pytest.raises(ValueError, match="differs from frozen"):
        builder("repair", record)


def test_fresh_replay_never_fits_and_rejects_seen_speakers(tmp_path, monkeypatch):
    import hashlib
    root = Path(__file__).resolve().parents[2]
    primary = runpy.run_path(str(root / "scripts/training_hard_real.py"))["main"]
    cache = tmp_path / "dev.jsonl"
    cache.write_text(json.dumps(raw()) + "\n", encoding="utf-8")
    run = tmp_path / "primary"
    monkeypatch.setattr(sys, "argv", ["fit", "fit", "--predictions", str(cache), "--output", str(run)])
    primary()
    dataset = tmp_path / "fresh"
    dataset.mkdir()
    r = raw("test")
    r.update(source="fresh-lecture", speaker="fresh-person", audio_sha256="fresh-audio")
    manifest = [{"id": r["id"], "text": r["reference"], "target_terms": r["target_terms"],
                 "source": r["source"], "speaker": r["speaker"], "split": "test"}]
    manifest_path = dataset / "manifest.jsonl"
    manifest_path.write_text(json.dumps(manifest[0]) + "\n", encoding="utf-8")
    hypotheses = dataset / "hypotheses.jsonl"
    hypotheses.write_text(json.dumps(r) + "\n", encoding="utf-8")
    inventory = dataset / "fa.jsonl"
    inventory.write_text(json.dumps({"id": r["id"], "context_terms": ["API"]}) + "\n", encoding="utf-8")
    ready = dataset / "READY.json"
    ready.write_text(json.dumps({"status": "ready", "real_human_audio": True,
        "manifest": str(manifest_path), "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "hypotheses": str(hypotheses), "fa_inventory": str(inventory)}), encoding="utf-8")
    entry = runpy.run_path(str(root / "scripts/training_frozen_replay.py"))["main"]
    output = tmp_path / "score"
    monkeypatch.setattr(sys, "argv", ["replay", "--run", str(run), "--ready", str(ready), "--output", str(output)])
    before = (run / "model.json").read_bytes()
    entry()
    report = json.loads((output / "report.json").read_text())
    assert report["fit_performed"] is False
    assert (run / "model.json").read_bytes() == before
    r["speaker"] = manifest[0]["speaker"] = "person"
    hypotheses.write_text(json.dumps(r) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest[0]) + "\n", encoding="utf-8")
    marker = json.loads(ready.read_text())
    marker["manifest_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    ready.write_text(json.dumps(marker), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["replay", "--run", str(run), "--ready", str(ready),
                                     "--output", str(tmp_path / "bad-fresh")])
    with pytest.raises(ValueError, match="speakers overlap"):
        entry()
