import pytest

from contextvoice.decision import Thresholds, apply_decisions, heard_first, trained
from contextvoice.training import DecisionModel
from contextvoice.training.features import FEATURE_NAMES
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span, Term, Transcript


def test_loaded_training_model_disabled_threshold_and_ties_are_respected(tmp_path):
    # Real loader/arithmetic, authored fixture: not measured training or calibration.
    n = len(FEATURE_NAMES)
    model = DecisionModel(
        [0.0] * n, [1.0] * n, [0.0] * n, 10.0, threshold=1.000001, ambiguity_margin=0.05
    )
    path = tmp_path / "fixture-model.json"
    model.save(path)
    engine = trained(path, thresholds=Thresholds(substitute_p=0.98, min_margin=0))
    ctx = ContextBundle(terms=[Term("Zed"), Term("Alpha")])
    span = Span("heard", 0, 1, [Candidate("Zed", 0.9), Candidate("Alpha", 0.8)])
    result = engine.decide(span, ctx=ctx)
    assert result.p > 0.99 and result.calibrated
    assert result.action == "ask" and result.suggested == "Alpha"
    assert result.reason != "backend_failure"
    output = apply_decisions(
        RichTranscript(spans=[span], base=Transcript("heard")), ctx, decider=engine
    )
    assert output.plain() == "heard"


def test_heard_first_factory_controls_review_hints():
    span = Span("cloud", 0, 1, [Candidate("Claude", 0.999)])
    hint = heard_first().decide(span)
    assert hint.action == "ask" and hint.suggested == "Claude" and hint.p is None
    quiet = heard_first(show_hints=False).decide(span)
    assert quiet.action == "keep" and quiet.choice == "cloud"


def test_training_factory_rejects_model_without_fitted_calibration(tmp_path):
    path = tmp_path / "not-calibrated.json"
    path.write_text('{"calibration":null}')
    with pytest.raises(ValueError, match="fitted calibration"):
        trained(path)
