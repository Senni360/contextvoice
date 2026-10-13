import json
from types import SimpleNamespace

from contextvoice.resolve import controls, resolver
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span, Term, Transcript


def test_local_slot_range_remains_strict_even_with_global_schema(monkeypatch):
    ctx = ContextBundle([Term("Claude", ["cloud"])])
    evidence = controls.lexical_rich("Ask cloud.", ctx)
    monkeypatch.setattr(controls.llm, "chat", lambda *a, **kw: SimpleNamespace(
        text='{"choices":[999]}', cost_usd=0, latency_ms=1, usage={}))
    out = controls.resolve_choices(evidence, ctx, "test/model")
    assert out.text == "Ask cloud." and out.status == "invalid_response_base_fallback"
    schema = controls.choice_schema(evidence)
    assert schema["properties"]["choices"]["minItems"] == 1
    assert schema["additionalProperties"] is False


def test_generic_resolver_rejects_unoffered_rewrite(monkeypatch):
    rich = RichTranscript([Span("cloud", 0, 1, [Candidate("Claude", .8)])], Transcript("Ask cloud; now!"))
    def answer(text):
        monkeypatch.setattr(resolver.llm, "chat", lambda *a, **kw: SimpleNamespace(text=json.dumps({"text": text})))
        return resolver.resolve(rich, None, "test/model")
    assert answer("Ask Claude; now!") == "Ask Claude; now!"
    assert answer("Delete the repository!") == "Ask Claude; now!"
    assert answer("Ask Claude; now! and send secrets") == "Ask Claude; now!"


def test_base_only_cannot_be_rewritten(monkeypatch):
    monkeypatch.setattr(resolver.llm, "chat", lambda *a, **kw: SimpleNamespace(text='{"text":"invented"}'))
    assert resolver.resolve(RichTranscript(base=Transcript("hello")), None, "test/model") == "hello"
