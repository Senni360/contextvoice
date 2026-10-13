import pytest

from contextvoice.fusion import suggestions
from contextvoice.fusion.suggestions import SuggestionConfig, suggest
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def ambiguous(rich):
    return [span for span in rich.spans if span.ambiguous]


def test_real_g2p_is_heard_first_lossless_and_context_only():
    transcript = Transcript("  NXD,\tNight!\n", engine="saved")
    ctx = ContextBundle(terms=[Term("NXT"), Term("NITE")])
    rich = suggest(transcript, ctx)
    assert rich.plain() == transcript.text
    assert "".join(s.heard for s in rich.spans) == transcript.text
    assert rich.base is transcript and rich.phones is None
    assert [(s.heard, s.candidates[1].text) for s in ambiguous(rich)] == [
        ("NXD", "NXT"),
        ("Night", "NITE"),
    ]
    for span in ambiguous(rich):
        assert span.candidates[0].text == span.heard == span.best
        assert span.candidates[1].source == "context"
        assert span.candidates[1].term in ctx.terms


@pytest.mark.parametrize("text", ["not", "never", "doesn't", "and", "the", "cat", "if else"])
def test_short_and_syntax_spans_cannot_be_proposed(text, monkeypatch):
    monkeypatch.setattr(suggestions, "g2p", lambda _: "a b c")
    rich = suggest(Transcript(text), ContextBundle(terms=[Term("Nevermore", [text])]))
    assert not ambiguous(rich)
    assert rich.plain() == text


@pytest.mark.parametrize(
    "text",
    [
        "cloud, burst",
        "cloud\nburst",
        "cloud/burst",
        "cloud.burst",
        "cloud_burst",
        "cloud-burst",
        "_cloud",
        "cloud_",
        "/cloud",
        "cloud/",
    ],
)
def test_no_boundary_crossings_or_identifier_fragments(text, monkeypatch):
    monkeypatch.setattr(suggestions, "g2p", lambda _: "a b c")
    rich = suggest(Transcript(text), ContextBundle(terms=[Term("CloudBurst", ["cloud burst"])]))
    assert not ambiguous(rich)


def test_context_terms_cannot_insert_newline_boundaries(monkeypatch):
    monkeypatch.setattr(suggestions, "g2p", lambda _: "a b c")
    ctx = ContextBundle(terms=[Term("cloud\nburst", ["cloud burst"])])
    assert not ambiguous(suggest(Transcript("cloud burst"), ctx))


@pytest.mark.parametrize(
    "heard,written",
    [
        ("window", "Windows"),
        ("program", "programming"),
        ("remote controls", "remote control"),
        ("cache", "cached"),
        ("reader", "readers"),
        ("software's", "software"),
    ],
)
def test_inflection_changes_are_excluded(heard, written, monkeypatch):
    monkeypatch.setattr(suggestions, "g2p", lambda _: "a b c")
    assert not ambiguous(suggest(Transcript(heard), ContextBundle(terms=[Term(written)])))


def test_no_word_count_changes_or_correct_term_subspans(monkeypatch):
    monkeypatch.setattr(suggestions, "g2p", lambda _: "a b c")
    ctx = ContextBundle(terms=[Term("CloudBurst"), Term("cloud burst")])
    assert not ambiguous(suggest(Transcript("cloud burst"), ctx))
    assert not ambiguous(suggest(Transcript("cloud"), ContextBundle(terms=[Term("CloudBurst")])))


def test_g2p_failure_discards_all_proposals_and_ignores_cached_ipa(monkeypatch):
    def unavailable(_):
        raise RuntimeError("backend absent")

    monkeypatch.setattr(suggestions, "g2p", unavailable)
    t = Transcript("Night and NXD")
    rich = suggest(t, ContextBundle(terms=[Term("NITE", ipa="n aɪ t"), Term("NXT")]))
    assert rich.plain() == t.text and not ambiguous(rich) and rich.phones is None


def test_bounds_and_determinism_do_not_change_input(monkeypatch):
    monkeypatch.setattr(suggestions, "g2p", lambda _: "a b c")
    ctx = ContextBundle(terms=[Term("Cloude"), Term("Cloudy"), Term("Clouds")])
    t = Transcript("cloud cloud cloud")
    cfg = SuggestionConfig(max_terms=2, max_alternatives=1, max_spans=2)
    a, b = suggest(t, ctx, config=cfg), suggest(t, ctx, config=cfg)
    assert a == b and a.plain() == t.text
    assert len(ambiguous(a)) == 2
    assert all(len(s.candidates) == 2 for s in ambiguous(a))
    assert [term.text for term in ctx.terms] == ["Cloude", "Cloudy", "Clouds"]
    assert not ambiguous(suggest(t, ctx, config=SuggestionConfig(max_tokens=2)))


def test_copy_actual_timing_without_using_asr_confidence():
    t = Transcript("NXD", [WordHyp("NXD", 1.2, 1.8, 0.999)])
    ctx = ContextBundle(terms=[Term("NXT")])
    a = ambiguous(suggest(t, ctx))[0]
    assert (a.start, a.end) == (1.2, 1.8)
    t.words[0].prob = 0.01
    assert ambiguous(suggest(t, ctx))[0].candidates == a.candidates
    t.words[0].text = "different"
    b = ambiguous(suggest(t, ctx))[0]
    assert (b.start, b.end) == (0.0, 0.0)


@pytest.mark.parametrize(
    "config",
    [
        {"max_span_words": 4},
        {"max_terms": 0},
        {"max_forms": 1.5},
        {"min_candidate_score": float("nan")},
    ],
)
def test_config_rejects_invalid_or_unbounded_search(config):
    with pytest.raises(ValueError):
        SuggestionConfig(**config)
