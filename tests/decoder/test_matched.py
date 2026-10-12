"""Common candidate independence and per-word recognized-phone gates (unit fixtures)."""

import json
from types import SimpleNamespace

import pytest

from contextvoice.decoder.controls import conservative_config
from contextvoice.decoder.matched import common_candidates, recognized_inventory, select_common
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp


def inputs(text="auth provide"):
    words = [
        WordHyp(part, i / len(text.split()), (i + 1) / len(text.split()), 0.2)
        for i, part in enumerate(text.split())
    ]
    return Transcript(text, words), ContextBundle(
        [Term("AuthProvider", ["auth provider"], ipa="a b")]
    )


def choose(messages, **kwargs):
    payload = json.loads(messages[-1]["content"])
    assert "reference" not in payload and "target_terms" not in payload
    return SimpleNamespace(
        text=json.dumps(
            {"choices": [{"span_id": s["span_id"], "candidate_id": 1} for s in payload["spans"]]}
        )
    )


def test_common_shortlist_never_uses_phone_functions(monkeypatch):
    from contextvoice import phonetics

    monkeypatch.setattr(
        phonetics,
        "g2p",
        lambda *a: pytest.fail("no inferred/ASR-derived phones in common shortlist"),
    )
    source, ctx = inputs()
    common = common_candidates(source, ctx, conservative_config())
    assert common.phones is None and common.plain() == source.text
    assert any(c.text == "AuthProvider" for s in common.spans for c in s.candidates)
    assert "".join(s.heard for s in common.spans) == source.text


def test_no_phone_and_phone_routes_start_with_identical_common_choices(monkeypatch):
    from contextvoice import phonetics

    monkeypatch.setattr(phonetics, "g2p", lambda *a: "a b")
    monkeypatch.setattr(phonetics, "phone_distance", lambda *a: 0)
    source, ctx = inputs()
    common = common_candidates(source, ctx, conservative_config())
    evidence = PhoneSeq([Phone("a", 0, 0.5, 1), Phone("b", 0.5, 1, 1)])
    results = []
    for phone_route in (False, True):
        result, _ = select_common(
            common,
            evidence,
            ctx,
            conservative_config(),
            "mock",
            phone_route=phone_route,
            chat_fn=choose,
        )
        results.append(result.rich.plain())
    assert results == ["AuthProvider", "AuthProvider"]
    assert common.plain() == "auth provide" and common.phones is None


def test_each_replaced_word_requires_actual_phone_evidence():
    source, ctx = inputs()
    common = common_candidates(source, ctx, conservative_config())
    evidence = PhoneSeq([Phone("a", 0, 0.25, 1), Phone("b", 0.25, 0.5, 1)])
    recognized, audit = recognized_inventory(common, evidence, conservative_config())
    assert recognized.plain() == source.text
    assert audit and all(not row["local_phone_evidence"] for row in audit)
    result, _ = select_common(
        common,
        evidence,
        ctx,
        conservative_config(),
        "mock",
        phone_route=True,
        chat_fn=lambda *a, **k: pytest.fail("missing word-local evidence must abstain"),
    )
    assert result.rich.plain() == source.text


def test_common_shortlist_preserves_negation_while_selecting_smaller_safe_span():
    source, ctx = inputs("not auth provide")
    common = common_candidates(source, ctx, conservative_config())
    result, _ = select_common(
        common, None, ctx, conservative_config(), "mock", phone_route=False, chat_fn=choose
    )
    assert result.rich.plain() == "not AuthProvider"
    assert all("not" not in s.heard for s in common.spans if s.ambiguous)


def test_common_shortlist_never_crosses_clause_punctuation():
    source, ctx = inputs("auth; provide")
    common = common_candidates(source, ctx, conservative_config())
    result, _ = select_common(
        common,
        None,
        ctx,
        conservative_config(),
        "mock",
        phone_route=False,
        chat_fn=lambda *a, **k: pytest.fail("no punctuation-crossing candidate allowed"),
    )
    assert result.rich.plain() == source.text


@pytest.mark.parametrize(
    "written,heard,forms",
    [
        ("useState", "use state", []),
        ("useState", "use state", ["useState", "use state"]),
        ("useState", "use state", ["use-state"]),
        ("ClickHouse", "click house", []),
        ("ClickHouse", "click house", ["ClickHouse", "click house"]),
    ],
)
def test_ambiguous_alias_cannot_bypass_guard_via_missing_or_alternate_forms(written, heard, forms):
    source, _ = inputs(heard)
    ctx = ContextBundle([Term(written, forms)])
    common = common_candidates(source, ctx, conservative_config())
    result, _ = select_common(
        common,
        None,
        ctx,
        conservative_config(),
        "mock",
        phone_route=False,
        chat_fn=lambda *a, **k: pytest.fail("ambiguous alias must not reach model"),
    )
    assert result.rich.plain() == source.text
