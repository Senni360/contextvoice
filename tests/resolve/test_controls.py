import json
from types import SimpleNamespace

import pytest

from contextvoice.resolve import Limits, resolve
from contextvoice.resolve import controls
from contextvoice.types import ContextBundle, Term, RichTranscript, Transcript


def context():
    return ContextBundle([Term("Claude", ["cloud"]), Term("useState", ["use state"]), Term("Clause", ["clause"])])


def test_reconstruct_preserves_every_gap_and_zero_choice():
    base = "  Don't use state; the cloud is dark.  "
    e = controls.lexical_rich(base, context())
    assert e.reconstruct([0] * len(e.ranges)) == base
    assert e.rich.phones is None
    choices = [next((i for i, c in enumerate(s.candidates) if c.text == "useState"), 0) for s in e.rich.spans]
    assert e.reconstruct(choices) == "  Don't useState; the cloud is dark.  "


def test_lexical_candidate_handles_asr_claws_without_claiming_phones():
    e = controls.lexical_rich("Edit the claws in the agreement.", context())
    assert any(c.text == "Clause" for s in e.rich.spans for c in s.candidates)
    payload = controls.choice_messages(e, context(), Limits())[1]["content"]
    assert "lexical_only_no_recognized_phones" in payload
    assert "reference" not in payload and "target_terms" not in payload
    assert e.rich.phones is None


@pytest.mark.parametrize("raw", ['{"choices":[true]}', '{"choices":[99]}', '{"choices":[]}',
                                  '{"choices":[1],"text":"Claude invented task"}', 'broken'])
def test_invalid_selection_fails_closed_to_unhinted(monkeypatch, raw):
    monkeypatch.setattr(controls.llm, "chat", lambda *a, **kw: SimpleNamespace(text=raw, cost_usd=.001, latency_ms=10, usage={}))
    e = controls.lexical_rich("The cloud moved.", context())
    out = controls.resolve_choices(e, context(), "openai/test")
    assert out.text == "The cloud moved."
    assert out.status == "invalid_response_base_fallback"
    assert out.cost_usd == .001 and out.latency_ms == 10


def test_selection_is_candidate_only_and_shared_budget(monkeypatch):
    calls = []
    def chat(messages, model, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text='{"choices":[1]}', cost_usd=.001, latency_ms=10, usage={})
    monkeypatch.setattr(controls.llm, "chat", chat)
    out = controls.resolve_choices(controls.lexical_rich("Ask cloud to review.", context()), context(), "openai/test")
    assert out.text == "Ask Claude to review."
    assert calls[0]["tag"] == "resolver-controls" and calls[0]["budget_usd"] == 2


def test_no_choices_or_silence_never_calls(monkeypatch):
    monkeypatch.setattr(controls.llm, "chat", lambda *a, **kw: pytest.fail("unnecessary call"))
    for base in ("", "Please open the window."):
        assert controls.resolve_choices(controls.lexical_rich(base, ContextBundle()), ContextBundle(), "openai/test").text == base


def test_original_api_tag_is_configurable_without_changing_default(monkeypatch):
    calls = []
    def chat(*a, **kw):
        calls.append(kw)
        return SimpleNamespace(text='{"text":"hello"}')
    monkeypatch.setattr(controls.llm, "chat", chat)
    r = RichTranscript(base=Transcript("hello"))
    resolve(r, None, "openai/test")
    resolve(r, None, "openai/test", limits=Limits(tag="resolver-controls"))
    assert [c["tag"] for c in calls] == ["resolver", "resolver-controls"]


def test_no_ollama_lane():
    with pytest.raises(ValueError, match="cloud only"):
        controls.resolve_choices(controls.lexical_rich("cloud", context()), context(), "ollama/test")


def test_hint_cannot_supply_unrelated_term():
    e = controls.lexical_rich("Move the window.", context(), biased="Claude")
    assert not any(c.text == "Claude" for s in e.rich.spans for c in s.candidates)


def test_existing_canonical_term_cannot_capture_neighbor():
    ctx = ContextBundle([Term("Rich", ["rich"])])
    e = controls.lexical_rich("Use Rich to format output.", ctx)
    assert e.ranges == []


def test_offers_ordinary_spoken_form_for_asr_error():
    e = controls.lexical_rich("Edit the claws in the agreement.", context())
    options = {c.text for s in e.rich.spans for c in s.candidates}
    assert "clause" in options and "Clause" in options


def test_spoken_form_does_not_swallow_punctuation():
    e = controls.lexical_rich("use, state", ContextBundle([Term("useState", ["use state"])]))
    assert all("use, state" != span.heard for span in e.rich.spans)


def test_dev_literal_veto_blocks_project_choice(monkeypatch):
    monkeypatch.setattr(controls.llm, "chat", lambda *a, **kw: SimpleNamespace(
        text='{"choices":[1]}', cost_usd=.001, latency_ms=10, usage={}))
    e = controls.lexical_rich("Edit the clause in the agreement.", context())
    out = controls.resolve_choices(e, context(), "openai/test")
    assert out.text == "Edit the clause in the agreement." and out.guarded_choices == 1
    assert out.vetoed_terms == ["Clause"]


def test_literal_veto_is_configurable(monkeypatch):
    monkeypatch.setattr(controls.llm, "chat", lambda *a, **kw: SimpleNamespace(
        text='{"choices":[1]}', cost_usd=.001, latency_ms=10, usage={}))
    e = controls.lexical_rich("Edit the clause in the agreement.", context(),
                              config=controls.LexicalConfig(literal_veto_patterns={}))
    assert controls.resolve_choices(e, context(), "openai/test").text == "Edit the Clause in the agreement."
