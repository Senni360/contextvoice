from types import SimpleNamespace

from contextvoice.decision import (
    Decider,
    DecisionContext,
    ScoreBackend,
    TrainingBackend,
    apply_decisions,
)
from contextvoice.fusion.result import FusedTranscript
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span, Term, Transcript


def test_adapter_preserves_exact_gaps_subtype_and_originals():
    spans = [
        Span("Use ", 0, 0),
        Span("use state", 0, 1, [Candidate("useState", 0.99)]),
        Span(".\n", 1, 1),
    ]
    rich = FusedTranscript(spans=spans, base=Transcript("Use use state.\n"))
    results = []
    output = apply_decisions(rich, decider=Decider(ScoreBackend()), decisions=results)
    assert isinstance(output, FusedTranscript)
    assert output.plain() == "Use use state.\n"
    assert output.base is rich.base and rich.spans[1].best == "useState"
    assert output.spans[1] is not rich.spans[1]
    assert results[1].action == "ask" and results[1].p is None
    assert output.spans[1].candidates[1].score == 0.99


def test_shared_rich_adapter_keeps_existing_join_contract():
    rich = RichTranscript(spans=[Span("hello", 0, 0), Span("world", 0, 0)])
    assert apply_decisions(rich).plain() == "hello world"


def test_adapter_preserves_real_heard_score_and_does_not_invent_confidence():
    heard = Candidate("cloud", 0.61, "asr")
    alternative = Candidate("Claude", 0.99, "context")
    rich = RichTranscript(spans=[Span("cloud", 0, 1, [alternative, heard])])
    output = apply_decisions(rich)
    assert output.spans[0].candidates[0] is heard
    assert output.spans[0].candidates[1] is alternative
    rich.spans[0].candidates = [alternative]
    output = apply_decisions(rich)
    assert output.spans[0].candidates[0].score == 0.0
    assert output.spans[0].candidates[1] is alternative


def model(action):
    return SimpleNamespace(
        predict=lambda features: 0.999,
        decide=lambda span, cs, ctx, **kw: {
            "action": action,
            "text": cs[0].text if action == "substitute" else span.heard,
            "candidate": cs[0].text,
            "probability": 0.999,
        },
    )


def test_training_saved_abstention_cannot_be_overridden():
    backend = TrainingBackend(
        model("abstain"), lambda *args, **kw: {}, calibration_id="fit", model_id="model"
    )
    span = Span("cloud", 0, 1, [Candidate("Claude", 0.99)])
    result = Decider(backend).decide(span, ctx=ContextBundle(terms=[Term("Claude")]))
    assert result.action == "ask" and result.choice == "cloud" and result.p == 0.999


def test_training_unsupported_terms_do_not_infer():
    backend = TrainingBackend(
        SimpleNamespace(), lambda *args, **kw: {}, calibration_id="fit", model_id="model"
    )
    span = Span("cloud", 0, 1, [Candidate("Claude", 0.99)])
    result = Decider(backend).decide(span, ctx=DecisionContext())
    assert result.action == "keep" and result.reason == "no_supported_context_candidate"
