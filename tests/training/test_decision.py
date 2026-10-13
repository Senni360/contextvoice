from __future__ import annotations

import json
from copy import deepcopy

import pytest

from contextvoice.training import FEATURE_NAMES, DecisionModel, extract_features
from contextvoice.training.data import Utterance, evaluate_text, load_utterances, partition_dev
from contextvoice.training.fit import fit_model, require_disjoint
from contextvoice.types import Candidate, ContextBundle, Span, Term, Transcript


def model() -> DecisionModel:
    return DecisionModel(
        [0.0] * len(FEATURE_NAMES),
        [1.0] * len(FEATURE_NAMES),
        [0.0] * len(FEATURE_NAMES),
        4.0,
        threshold=0.9,
    )


def example(role: str, value: float, label: int, i: int = 0) -> dict:
    features = dict.fromkeys(FEATURE_NAMES, 0.0)
    features["format_restoration"] = value
    return {
        "features": features,
        "label": label,
        "span_id": f"{role}:{i}",
        "candidate": "useState",
        "source_group": role,
        "speaker": role,
        "utterance_id": f"{role}:{i}",
        "split": "dev",
    }


def test_features_have_no_reference_inputs_and_roundtrip(tmp_path):
    term = Term("useState", ["use state"], kind="identifier")
    candidate = Candidate("useState", 0.95, "context", term)
    span = Span("use state", 0, 1, [Candidate("use state", 0.8), candidate])
    features = extract_features(
        span, candidate, ContextBundle([term]), transcript="rename use state"
    )
    assert tuple(features) == FEATURE_NAMES
    assert features["format_restoration"] == 1
    assert features["exact_spoken_form"] == 1
    path = tmp_path / "model.json"
    fitted = model()
    fitted.save(path)
    loaded = DecisionModel.load(path)
    assert loaded.predict(features) == fitted.predict(features)
    assert loaded.decide(span, span.candidates, ContextBundle([term]))["action"] == "substitute"
    assert loaded.decide(span, span.candidates, ContextBundle()) == {
        "action": "keep",
        "text": "use state",
        "probability": None,
        "candidate": None,
        "reason": "no_supported_replacement",
    }


def test_ambiguity_and_duplicate_candidates_preserve_heard():
    fitted = model()
    a, b = Candidate("useState", 0.9), Candidate("use_state", 0.9)
    span = Span("use state", 0, 1, [a, b])
    ctx = ContextBundle([Term("useState"), Term("use_state")])
    decision = fitted.decide(span, [a, a, b], ctx)
    assert decision["action"] == "abstain"
    assert decision["text"] == span.heard
    assert decision["reason"] == "ambiguous_candidates"
    assert fitted.decide(span, [a, a], ctx)["action"] == "substitute"
    fitted.threshold = 1.000001
    assert fitted.decide(span, [a], ctx)["action"] == "abstain"


def test_feature_and_artifact_mismatch_rejected(tmp_path):
    fitted = model()
    features = dict.fromkeys(FEATURE_NAMES, 0.0)
    features["extra"] = 1
    with pytest.raises(ValueError, match="exactly match"):
        fitted.predict(features)
    features.pop("extra")
    features["candidate_score"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        fitted.predict(features)
    data = fitted.to_dict()
    data["feature_names"].reverse()
    path = tmp_path / "model.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="contract"):
        DecisionModel.load(path)


@pytest.mark.parametrize("identity", ["source_group", "speaker", "utterance_id", "audio_sha256"])
def test_split_rejects_each_shared_identity(identity):
    train = example("train", 1, 1)
    calibration = example("calibration", 1, 1)
    train[identity] = calibration[identity] = "same"
    with pytest.raises(ValueError, match="overlap"):
        require_disjoint({"train": [train], "calibration": [calibration]})


def test_test_rows_never_fit():
    train = example("train", 0, 0)
    train["split"] = "test"
    with pytest.raises(ValueError, match="development"):
        require_disjoint({"train": [train]})


def test_validation_does_not_affect_fit_or_threshold():
    train = [example("train", i % 2, i % 2, i) for i in range(30)]
    calibration = [example("calibration", i % 2, i % 2, i) for i in range(20)]
    validation = [example("validation", i % 2, i % 2, i) for i in range(10)]
    a, report = fit_model(train, calibration, validation)
    changed = deepcopy(validation)
    for row in changed:
        row["label"] = 1 - row["label"]
    b, _ = fit_model(train, calibration, changed)
    assert a.to_dict() == b.to_dict()
    assert a.threshold <= 1
    assert report["validation"]["operating_point"]["unsafe"] == 0
    assert report["validation"]["operating_point"]["safe"] == 5


def test_insufficient_calibration_support_disables_substitution():
    train = [example("train", i % 2, i % 2, i) for i in range(30)]
    calibration = [example("calibration", 0, 0, 0), example("calibration", 1, 1, 1)]
    validation = [example("validation", 1, 1)]
    fitted, _ = fit_model(train, calibration, validation)
    assert fitted.threshold > 1


def test_source_and_speaker_partition_discards_crossed_cells():
    rows = [
        Utterance(f"{s}:{p}", {}, Transcript(""), ContextBundle(), s, p)
        for s in ("a", "b", "c")
        for p in ("x", "y", "z")
    ]
    partitions, report = partition_dev(rows)
    assert report["crossed_source_speaker_rows_discarded"] == 6
    assert [len(partitions[r]) for r in ("train", "calibration", "validation")] == [1, 1, 1]
    for axis in ("source_group", "speaker"):
        sets = [{getattr(u, axis) for u in group} for group in partitions.values()]
        assert not any(a & b for i, a in enumerate(sets) for b in sets[i + 1 :])


def test_loader_drops_heldout_before_looking_up_context_or_text(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "manifest.jsonl").write_text(
        json.dumps(
            {
                "id": "heldout",
                "context_id": "missing",
                "split": "test",
            }
        )
        + "\n"
    )
    predictions = tmp_path / "hypotheses.jsonl"
    predictions.write_text(json.dumps({"id": "heldout", "status": "ok"}) + "\n")
    utterances, report = load_utterances(predictions, dataset)
    assert utterances == []
    assert report["skipped"] == {"heldout_split": 1}


def test_evaluation_retains_asr_failures_and_reports_missing_rows(tmp_path):
    dataset = tmp_path / "dataset"
    (dataset / "contexts").mkdir(parents=True)
    (dataset / "contexts" / "ctx.json").write_text(json.dumps({"terms": [{"text": "API"}]}))
    manifest = [
        {
            "id": name,
            "context_id": "ctx",
            "split": "test",
            "source": "talk",
            "speaker": "speaker",
            "text": "Use the API",
            "target_terms": ["API"],
        }
        for name in ("failed", "missing")
    ]
    (dataset / "manifest.jsonl").write_text("\n".join(map(json.dumps, manifest)))
    predictions = tmp_path / "hypotheses.jsonl"
    predictions.write_text(json.dumps({"id": "failed", "status": "error", "heard_text": None}))
    utterances, report = load_utterances(predictions, dataset, dev_only=False, split="test")
    assert report["missing_hypothesis_ids"] == ["missing"]
    assert report["failed_asr_rows_retained"] == 1
    metrics = evaluate_text(utterances, model())
    for row in metrics.values():
        assert row["target_count"] == 1
        assert row["target_hits"] == 0
        assert row["word_errors"] == row["reference_words"] == 3
        assert row["term_fa_unknown_rows"] == 1


def test_empty_evaluation_is_not_a_perfect_score():
    with pytest.raises(ValueError, match="no saved ASR"):
        evaluate_text([], model())
