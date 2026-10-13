"""Research proposal safety and pronunciation regressions, CPU-only and offline."""

from dataclasses import asdict

import pytest

from contextvoice.context.spoken_candidates import (
    SpokenConfig,
    expand_context,
    resolver_context,
    suggest,
)
from contextvoice.types import ContextBundle, Term, Transcript


def offers(rich):
    return [
        (span.heard, candidate.text) for span in rich.spans for candidate in span.candidates[1:]
    ]


@pytest.mark.parametrize(
    "heard", ["Use N I T E objects.", "Use night objects.", "Use knight objects."]
)
def test_acronym_spoken_variants_keep_exact_heard(heard):
    tr = Transcript(heard)
    ctx = ContextBundle([Term("NITE")])
    rich = suggest(tr, ctx)
    assert rich.plain() == heard
    assert "".join(s.heard for s in rich.spans) == heard
    assert rich.phones is None
    assert any(term == "NITE" for _, term in offers(rich))
    assert all(s.candidates[0].text == s.heard for s in rich.spans if s.ambiguous)


def test_fused_acronym_pair_requires_both_entities():
    tr = Transcript("That XMLHTB request failed.")
    both = suggest(tr, ContextBundle([Term("XML"), Term("HTTP")]))
    one = suggest(tr, ContextBundle([Term("XML")]))
    assert ("XMLHTB", "XML HTTP") in offers(both)
    assert all(candidate != "XML HTTP" for _, candidate in offers(one))
    assert both.plain() == one.plain() == tr.text


def test_model_aliases_cannot_promote_an_absent_entity_or_mutate_bundle():
    ctx = ContextBundle(
        [Term("NITE", spoken_forms=["night"], ipa="cached")], ["prior text"], "summary"
    )
    before = asdict(ctx)
    expanded = expand_context(ctx, {"NITE": ["knight"], "Injected": ["night"]})
    assert asdict(ctx) == before
    assert [t.text for t in expanded.terms] == ["NITE"]
    assert "knight" in expanded.terms[0].spoken_forms
    assert expanded.terms[0].ipa is None
    expanded.terms[0].spoken_forms.append("changed")
    assert "changed" not in ctx.terms[0].spoken_forms


def test_confusion_memory_requires_current_context_and_never_selects():
    memory = [{"heard": "penelope", "term": "Pernilla", "count": 2}]
    tr = Transcript("Meet Penelope tomorrow.")
    cfg = SpokenConfig(memory=True)
    present = suggest(tr, ContextBundle([Term("Pernilla")]), config=cfg, memory=memory)
    absent = suggest(tr, ContextBundle([Term("NITE")]), config=cfg, memory=memory)
    assert ("Penelope", "Pernilla") in offers(present)
    assert all(c != "Pernilla" for _, c in offers(absent))
    assert present.plain() == absent.plain() == tr.text


def test_memory_and_aliases_cannot_swallow_negation():
    cfg = SpokenConfig(memory=True)
    tr = Transcript("  Never use this.\nDo not use that.  ")
    rich = suggest(
        tr,
        ContextBundle([Term("NITE")]),
        config=cfg,
        aliases={"NITE": ["never", "not"]},
        memory=[
            {"heard": "never", "term": "NITE", "count": 20},
            {"heard": "not", "term": "NITE", "count": 20},
        ],
    )
    assert rich.plain() == tr.text
    assert not offers(rich)


def test_correct_identifiers_and_empty_inputs_are_preserved():
    ctx = ContextBundle([Term("NITE"), Term("HTTP"), Term("XML")])
    for text in ("Use NITE and XML HTTP.", "", " \n "):
        rich = suggest(Transcript(text), ctx)
        assert rich.plain() == text
        assert not offers(rich)
    assert suggest(Transcript("Use night."), None).plain() == "Use night."


def test_invalid_scores_and_limits_fail_before_search():
    with pytest.raises(ValueError):
        SpokenConfig(max_forms=100)
    with pytest.raises(ValueError):
        SpokenConfig(max_proxy_distance=float("nan"))


def test_zero_support_memory_is_excluded_and_proposals_are_bounded():
    cfg = SpokenConfig(memory=True, max_spans=2, max_alternatives=2)
    tr = Transcript("Penelope and night and knight and night.")
    ctx = ContextBundle([Term("NITE"), Term("Pernilla")])
    rich = suggest(
        tr, ctx, config=cfg, memory=[{"heard": "penelope", "term": "Pernilla", "count": 0}]
    )
    assert len([s for s in rich.spans if s.ambiguous]) <= 2
    assert all(len(s.candidates) <= 3 for s in rich.spans)
    assert all(c != "Pernilla" for _, c in offers(rich))
    assert rich.plain() == tr.text


def test_focused_context_transports_candidate_terms_and_verbatim_prior_mentions():
    terms = [Term(f"other{i}") for i in range(80)] + [Term("NITE")]
    prior = "ordinary old history. " * 100 + "NITE object model represents annotations."
    ctx = ContextBundle(terms, [prior], "Corpus annotation tools")
    before = asdict(ctx)
    rich = suggest(Transcript("Use night objects."), ctx)
    focused = resolver_context(ctx, rich, aliases={"NITE": ["night"]})
    assert {t.text for t in focused.terms} == {t.text for t in ctx.terms}
    assert asdict(ctx) == before
    assert focused.top_terms(1)[0].text == "NITE"
    assert "night" in focused.top_terms(1)[0].spoken_forms[:4]
    assert any("NITE object model" in s for s in focused.snippets)
    assert all(s in prior for s in focused.snippets)
    assert all("Use night objects" not in s for s in focused.snippets)


@pytest.mark.parametrize("heard", ["Open C:/barsh next.", "Use _barsh next.", "Use do-not next."])
def test_memory_does_not_replace_path_fragments_or_hyphenated_negation(heard):
    rich = suggest(
        Transcript(heard),
        ContextBundle([Term("Bash")]),
        config=SpokenConfig(memory=True),
        memory=[
            {"heard": "barsh", "term": "Bash", "count": 10},
            {"heard": "do-not", "term": "Bash", "count": 10},
        ],
    )
    assert not offers(rich)
    assert rich.plain() == heard
