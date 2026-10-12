"""Boundary safety fixtures, not real-acoustic accuracy measurements."""

import json
from types import SimpleNamespace

import pytest

from contextvoice.decoder import ConstrainedSpanDecoder
from contextvoice.decoder.spans import _boundary_safe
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


def context():
    return ContextBundle([Term("useState", ["use state"], ipa="j u z s t eɪ t")])


def phones(symbols, start=0, end=1):
    width = (end - start) / len(symbols)
    return PhoneSeq(
        [
            Phone(symbol, start + i * width, start + (i + 1) * width, 0.9)
            for i, symbol in enumerate(symbols)
        ]
    )


def no_call(messages, **kwargs):
    pytest.fail("a boundary-deleting candidate must not reach the model")


def test_raw_negation_with_full_coverage_abstains():
    source = Transcript(
        "not use state",
        [
            WordHyp("not", 0, 0.3, 0.2),
            WordHyp("use", 0.3, 0.65, 0.2),
            WordHyp("state", 0.65, 1, 0.2),
        ],
    )
    evidence = phones(["n", "ɑ", "t", "j", "u", "z", "s", "t", "eɪ", "t"])
    result = ConstrainedSpanDecoder(chat_fn=no_call, g2p=lambda _: "").transcribe(
        source, evidence, context()
    )
    assert result.rich.plain() == source.text
    assert result.status == "abstained:no_admissible_choices"


def test_raw_internal_semicolon_with_matching_phones_abstains():
    source = Transcript(
        '"use; state"', [WordHyp('"use;', 0, 0.5, 0.2), WordHyp('state"', 0.5, 1, 0.2)]
    )
    result = ConstrainedSpanDecoder(chat_fn=no_call, g2p=lambda _: "").transcribe(
        source, phones(["j", "u", "z", "s", "t", "eɪ", "t"]), context()
    )
    assert result.rich.plain() == source.text
    assert result.status == "abstained:no_admissible_choices"


@pytest.mark.parametrize(
    "heard",
    [
        "not use state",
        "never use state",
        "don't use state",
        "can’t use state",
        "use; state",
        "use\nstate",
    ],
)
def test_supplied_heard_first_candidates_get_the_same_boundary_gate(heard):
    ctx = context()
    rich = FusedTranscript(
        [Span(heard, 0, 1, [Candidate(heard, 0.2), Candidate("useState", 0.9, term=ctx.terms[0])])],
        base=Transcript(heard),
        phones=phones(["j", "u", "z", "s", "t", "eɪ", "t"]),
    )
    result = ConstrainedSpanDecoder(chat_fn=no_call, g2p=lambda _: "").decode(rich, ctx)
    assert result.rich.plain() == heard
    assert rich.spans[0].candidates[0].text == heard


def test_smaller_safe_span_can_restore_identifier_after_negation():
    source = Transcript(
        'not "use state"!',
        [
            WordHyp("not", 0, 0.3, 0.99),
            WordHyp('"use', 0.3, 0.65, 0.2),
            WordHyp('state"!', 0.65, 1, 0.2),
        ],
    )

    def select(messages, **kwargs):
        spans = json.loads(messages[-1]["content"])["spans"]
        assert all(s["heard"] == "use state" for s in spans)
        return SimpleNamespace(
            text=json.dumps(
                {"choices": [{"span_id": s["span_id"], "candidate_id": 1} for s in spans]}
            )
        )

    result = ConstrainedSpanDecoder(chat_fn=select, g2p=lambda _: "").transcribe(
        source, phones(["j", "u", "z", "s", "t", "eɪ", "t"], 0.3, 1), context()
    )
    assert result.rich.plain() == 'not "useState"!'


def test_boundary_gate_preserves_negation_counts_and_punctuation_location():
    assert _boundary_safe("not use state", "not useState")
    assert not _boundary_safe("not not use state", "not useState")
    assert not _boundary_safe("use; state", "useState;")
    assert _boundary_safe("use; state", "use; State")
    assert _boundary_safe("notification state", "notificationState")
