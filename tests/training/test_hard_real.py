from __future__ import annotations

import json

import pytest

from contextvoice.training.hard_real import (
    digest, fit_hard, identities, load_hard_rows, partition_connected, replay,
    require_heldout, snapshot_inputs,
)
from contextvoice.training.data import Utterance, evaluate_text, make_examples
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
