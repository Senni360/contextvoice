import json
from types import SimpleNamespace

import pytest

from contextvoice.resolve.incremental import IncrementalConfig, IncrementalResolver, StreamingCorrector
from contextvoice.types import ContextBundle, Term, Transcript


def reply(text):
    return SimpleNamespace(text=json.dumps({"tail": text}), cost_usd=0.001,
                           request_latency_ms=25, provider="fixture", model="fixture",
                           usage={"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80}})


def test_tail_only_frozen_context_and_finalization():
    calls = []
    ctx = ContextBundle(terms=[Term("useState")], snippets=["prior only"])

    def chat(messages, model, **kwargs):
        calls.append((messages, kwargs))
        tail = json.loads(messages[-1]["content"])["tail"]
        return reply(tail.replace("use state", "useState").replace("off provider", "AuthProvider"))

    session = IncrementalResolver(ctx, allow_cloud=True, chat_fn=chat)
    ctx.snippets.append("future forbidden")
    partial = session.update("rename use state in off", stable_until=len("rename use state "))
    assert partial.text == "rename useState in off"
    assert partial.committed_chars == len("rename use state ")
    done = session.update("rename use state in off provider", final=True)
    assert done.text == "rename useState in AuthProvider"
    assert done.cached_tokens == 80
    assert json.loads(calls[1][0][-1]["content"])["tail"] == "in off provider"
    assert calls[0][0][0] == calls[1][0][0]
    assert "future forbidden" not in str(calls)
    assert calls[0][1]["tag"] == "s3-v-fast"
    assert session.update("rename use state in off provider", final=True).llm_calls == 0
    with pytest.raises(ValueError, match="finalized"):
        session.update("rename use state in off provider again", final=True)


def test_unstable_tail_never_sent_and_prefix_revision_is_atomic():
    calls = []
    session = IncrementalResolver(allow_cloud=True, chat_fn=lambda *a, **k: calls.append(a) or reply("stable"))
    assert session.update("stable provisional").llm_calls == 0
    session.update("stable revised", stable_until=7)
    with pytest.raises(ValueError, match="prefix changed"):
        session.update("changed revised", final=True)
    assert session.update("stable final", final=True).committed_chars == 12
    assert len(calls) == 2


@pytest.mark.parametrize("output", ["{}", "[]", '{"tail": 1}', '{"tail":""}', '{"tail":"x","extra":1}', "not json"])
def test_malformed_provider_falls_back_without_leaking(output):
    def chat(*args, **kwargs):
        result = reply("")
        result.text = output
        return result
    result = IncrementalResolver(allow_cloud=True, chat_fn=chat).update("private fixture", final=True)
    assert result.text == "private fixture"
    assert result.status == "fallback:provider_error"
    assert "private fixture" not in repr(result)


def test_exception_text_is_never_exposed():
    def chat(*args, **kwargs):
        raise RuntimeError("secret/private prompt echoed by provider")
    session = IncrementalResolver(allow_cloud=True, chat_fn=chat)
    result = session.update("heard words", final=True)
    assert result.status == "fallback:provider_error"
    assert "secret" not in repr(result)
    assert result.text == "heard words"


def test_gate_seams_and_rejected_proposal_retained():
    session = IncrementalResolver(allow_cloud=True, chat_fn=lambda *a, **k: reply("CLAUDE"),
                                  gate_fn=lambda heard, proposed, ctx: heard)
    result = session.update(" cloud ", final=True)
    assert result.text == " cloud "
    assert result.proposed_tail == " CLAUDE "
    assert result.status == "ok:gated"


def test_gate_failure_retains_heard_not_model():
    def gate(*args):
        raise RuntimeError("private")
    result = IncrementalResolver(allow_cloud=True, chat_fn=lambda *a, **k: reply("other"), gate_fn=gate).update("heard", final=True)
    assert result.text == "heard"
    assert result.status == "fallback:gate_error"


def test_limits_and_whitespace_do_not_call_provider():
    def chat(*args, **kwargs):
        pytest.fail("must not dispatch")
    session = IncrementalResolver(allow_cloud=True, chat_fn=chat)
    assert session.update(" ", stable_until=1).status == "skipped:whitespace"
    result = session.update(" " + "語" * 3000, final=True)
    assert result.status == "fallback:request_too_large"
    assert result.llm_calls == 0


@pytest.mark.parametrize("kwargs", [{"stable_until": 2}, {"stable_until": -1}, {"stable_until": True}, {"final": 1}])
def test_invalid_boundary_or_final_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        IncrementalResolver(allow_cloud=True).update("word tail", **kwargs)


def test_boundary_cannot_move_backwards():
    session = IncrementalResolver(allow_cloud=True, chat_fn=lambda *a, **k: reply("word"))
    session.update("word tail", stable_until=5)
    with pytest.raises(ValueError, match="backwards"):
        session.update("word tail", stable_until=0)


def test_requires_explicit_cloud_opt_in():
    with pytest.raises(ValueError, match="allow_cloud"):
        IncrementalResolver()


def test_streaming_callback_corrects_only_chunk_and_ignores_late_context():
    calls = []
    def chat(messages, *args, **kwargs):
        calls.append(messages)
        return reply("AuthProvider")
    correct = StreamingCorrector(ContextBundle(snippets=["strictly prior"]), allow_cloud=True, chat_fn=chat)
    output = correct(Transcript("off provider"), ContextBundle(snippets=["future secret"]), "rename useState in", True)
    assert output == "AuthProvider"
    assert json.loads(calls[0][-1]["content"]) == {"left_context": "rename useState in", "tail": "off provider"}
    assert "future secret" not in str(calls)
    assert correct.last_result.status == "ok"


@pytest.mark.parametrize("kwargs", [{"timeout": 0}, {"budget_usd": -1}, {"output_tokens": 2000}, {"max_request_bytes": 9000}, {"left_context_chars": -1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        IncrementalConfig(**kwargs)
