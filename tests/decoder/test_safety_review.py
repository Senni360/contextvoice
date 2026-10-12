"""Decoder-owned regressions from the independent integration review.

Injected phones here verify safeguards; they are not acoustic accuracy evidence.
"""

import json
from types import SimpleNamespace

import pytest

from contextvoice.decoder import ConstrainedSpanDecoder, decode
from contextvoice.fusion.result import FusedTranscript
from contextvoice.types import (
    Candidate,
    ContextBundle,
    Phone,
    PhoneSeq,
    Span,
    Term,
    Transcript,
    WordHyp,
)


def choose(messages, **kwargs):
    spans = json.loads(messages[-1]["content"])["spans"]
    return SimpleNamespace(
        text=json.dumps(
            {"choices": [{"span_id": span["span_id"], "candidate_id": 1} for span in spans]}
        )
    )


def evidence(start=0, end=1):
    symbols = ["j", "u", "z", "s", "t", "eɪ", "t"]
    width = (end - start) / len(symbols)
    return PhoneSeq(
        [
            Phone(symbol, start + i * width, start + (i + 1) * width, 0.9)
            for i, symbol in enumerate(symbols)
        ]
    )


def context():
    return ContextBundle([Term("useState", ["use state"], ipa="j u z s t eɪ t")])


def decoder(chat=choose):
    return ConstrainedSpanDecoder(chat_fn=chat, g2p=lambda _: "")


def test_accepted_incoming_fusion_order_survives_phone_abstention():
    term = context().terms[0]
    rich = FusedTranscript(
        [
            Span(
                "use state",
                0,
                1,
                [Candidate("useState", 1, "context", term), Candidate("use state", 0.8)],
            )
        ],
        base=Transcript("use state"),
    )
    result = decode(rich, ctx=context(), chat_fn=lambda *a, **k: pytest.fail("already accepted"))
    assert result.plain() == "useState"
    assert result.annotated() == rich.annotated()
    assert result.spans[0].candidates is not rich.spans[0].candidates


def test_incoming_suggestions_survive_invalid_model_reply_in_original_order():
    term = context().terms[0]
    rich = FusedTranscript(
        [
            Span(
                "use state",
                0,
                1,
                [Candidate("use state", 0.8), Candidate("useState", 0.9, "context", term)],
            )
        ],
        base=Transcript("use state"),
        phones=evidence(),
    )
    result = decoder(lambda *a, **k: SimpleNamespace(text='{"choices":[]}')).decode(rich, context())
    assert result.status.startswith("fallback:")
    assert result.rich.plain() == "use state" and result.rich.annotated() == rich.annotated()


def test_missing_repeated_lexical_word_cannot_be_swallowed():
    source = Transcript(
        "use use state", [WordHyp("use", 0.5, 1, 0.2), WordHyp("state", 1, 1.5, 0.2)]
    )
    result = decoder().transcribe(source, evidence(0.5, 1.5), context())
    assert result.rich.plain() == source.text and result.status.startswith("abstained:")


def test_successful_raw_choice_is_lossless_around_lexical_core():
    source = Transcript(
        '  "use state",  now!\n',
        [
            WordHyp('"use', 0, 0.5, 0.2),
            WordHyp('state",', 0.5, 1, 0.2),
            WordHyp("now!", 1, 1.5, 0.99),
        ],
    )
    result = decoder().transcribe(source, evidence(), context())
    assert result.rich.plain() == '  "useState",  now!\n'
    assert isinstance(result.rich, FusedTranscript)


def test_sparse_phone_evidence_cannot_delete_uncertain_neighbors():
    source = Transcript(
        "delete user please",
        [WordHyp("delete", 0, 1, 0.2), WordHyp("user", 1, 2, 0.2), WordHyp("please", 2, 3, 0.2)],
    )
    result = decoder().transcribe(source, evidence(1.1, 1.2), context())
    assert result.rich.plain() == source.text and result.status.startswith("abstained:")


@pytest.mark.parametrize("kind", ["negative", "reversed", "out_of_order", "overlapping"])
def test_malformed_phone_chronology_cannot_authorize_replacement(kind):
    seq = evidence()
    if kind == "negative":
        seq.phones[0].start = -0.01
    elif kind == "reversed":
        seq.phones[0].start, seq.phones[0].end = 0.2, 0.1
    elif kind == "out_of_order":
        seq.phones.reverse()
    else:
        seq.phones[1].start = seq.phones[0].start
    source = Transcript("user", [WordHyp("user", 0, 1, 0.2)])
    result = decoder().transcribe(source, seq, context())
    assert result.rich.plain() == source.text and result.status.startswith("abstained:")


def test_default_coverage_remains_conservative():
    assert decoder().min_phone_coverage == 0.5


def test_ctc_coverage_diagnostics_distinguish_sparse_runs_from_missing_speech(monkeypatch):
    from contextvoice.decoder import experiment

    monkeypatch.setattr(experiment, "g2p", lambda text: "j u z s t eɪ t")
    source = Transcript("user", [WordHyp("user", 0, 1, 0.2)])
    sparse = evidence(0.2, 0.3)
    audit = experiment.eligibility_audit(source, sparse, 0.5)
    row = audit["words"][0]
    assert row["reason"] == "low_union_coverage"
    assert row["recognized_to_expected_count"] == 1
    assert row["phone_union_coverage"] == pytest.approx(0.1)


def test_report_metrics_match_shared_boundary_and_unicode_policy():
    from contextvoice.decoder.metrics import summarize

    rows = [
        {
            "reference": "useState + C++",
            "target_terms": ["useState"],
            "context_terms": ["useState"],
            "output": {"text": "useStateExtra + C++"},
        }
    ]
    result = summarize(rows, "output")
    assert result["term_hits"] == 0 and result["word_errors"] == 1
