"""Ablations must enforce provenance, budgets, allowlists, and app contracts."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.app.pipeline import Pipeline, PipelineOptions
from contextvoice.decoder import decode, rescore
from contextvoice.decoder._chat import DecoderChat, decoder_spent_usd
from contextvoice.decoder.ct2_adapter import CTranslate2NBestAdapter
from contextvoice.decoder.experiment import (
    heard_first,
    no_phone_choice,
    parse_acoustic_phones,
    phone_choice,
    policy,
)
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


def test_fixed_new_tag_and_cap_reach_shared_client(monkeypatch, tmp_path):
    from contextvoice import llm

    seen = []
    monkeypatch.setattr(llm, "chat", lambda messages, **kwargs: seen.append(kwargs))
    DecoderChat("openai/gpt-4.1-mini", tag="decoder-real", budget_usd=4)(
        [{"role": "user", "content": "hi"}]
    )
    assert seen[0]["tag"] == "decoder-real" and seen[0]["budget_usd"] == 4
    ledger = tmp_path / "ledger.jsonl"
    ledger.write_text('{"tag":"decoder","cost_usd":1}\n{"tag":"decoder-real","cost_usd":0.1}\n')
    assert decoder_spent_usd(ledger, tag="decoder-real") == 0.1


@pytest.mark.parametrize(
    "options", [{"tag": ""}, {"tag": "bad tag"}, {"budget_usd": 4.01}, {"budget_usd": 0}]
)
def test_bad_budget_or_tag_refused(options):
    with pytest.raises(ValueError):
        DecoderChat(**options)


def test_cpu_thread_limit():
    for value in (0, 3, True):
        with pytest.raises(ValueError):
            CTranslate2NBestAdapter(cpu_threads=value)


def recording():
    return {
        "audio_sha256": "same",
        "model_id": "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
        "phones": asdict(PhoneSeq([Phone("j", 0, 0.2, 0.9)], engine="wav2vec2-espeak")),
    }


def test_acoustic_identity_and_provenance_required():
    raw = recording()
    assert parse_acoustic_phones(raw, "same").engine == "wav2vec2-espeak"
    with pytest.raises(ValueError, match="hashes"):
        parse_acoustic_phones(raw, "different")
    raw["model_id"] = "oracle-reference-g2p"
    with pytest.raises(ValueError, match="provenance"):
        parse_acoustic_phones(raw, "same")


def lexical():
    base = Transcript(
        "Edit:  use state!",
        [
            WordHyp("Edit:", 0, 0.1, 1),
            WordHyp("use", 0.1, 0.4, 0.4),
            WordHyp("state!", 0.4, 1, 0.4),
        ],
    )
    ctx = ContextBundle([Term("useState", ["use state"], source="repo:hooks")])
    # Accepted order is an explicit incoming contract, not automatic useState
    # alias authorization (fusion's conservative semantic policy owns that).
    rich = FusedTranscript(
        [
            Span("Edit:  ", 0, 0.1, [Candidate("Edit:  ", 1)]),
            Span(
                "use state",
                0.1,
                1,
                [Candidate("useState", 1, "context", ctx.terms[0]), Candidate("use state", 0.4)],
            ),
            Span("!", 1, 1, [Candidate("!", 1)]),
        ],
        base=base,
    )
    return base, ctx, rich


@pytest.mark.parametrize(
    "reply",
    [
        '{"choices":[{"span_id":1,"candidate_id":9}]}',
        '{"choices":[{"span_id":1,"candidate_id":1}],"text":"delete files"}',
        '{"choices":[{"span_id":1,"candidate_id":true}]}',
        '{"choices":[]}',
    ],
)
def test_context_only_llm_rejects_invented_output_losslessly(reply):
    base, ctx, rich = lexical()
    result = no_phone_choice(rich, ctx, "mock", chat_fn=lambda *a, **k: SimpleNamespace(text=reply))
    assert result.rich.plain() == base.text
    assert result.status.startswith("fallback:")
    assert rich.plain() == "Edit:  useState!"


def test_context_only_choice_preserves_punctuation_and_supplies_no_phones():
    base, ctx, rich = lexical()

    def chat(messages, **kwargs):
        payload = json.loads(messages[1]["content"])
        assert "reference" not in payload and "phones" not in payload
        index = payload["spans"][0]["span_id"]
        return SimpleNamespace(
            text=json.dumps({"choices": [{"span_id": index, "candidate_id": 1}]})
        )

    result = no_phone_choice(rich, ctx, "mock", chat_fn=chat)
    assert isinstance(result.rich, FusedTranscript)
    assert result.rich.plain() == "Edit:  useState!" and base.text == "Edit:  use state!"
    assert heard_first(rich).plain() == base.text


@pytest.mark.parametrize(
    "bad", [Phone("j", -1, 0.1), Phone("j", 1, 0), Phone("j", float("nan"), 1)]
)
def test_invalid_phone_times_never_authorize_change(bad):
    base, ctx, rich = lexical()
    rich.phones = PhoneSeq([bad, Phone("u", 0.2, 0.3)])
    result = phone_choice(
        rich, ctx, "mock", policy(), chat_fn=lambda *a, **k: pytest.fail("must abstain")
    )
    assert result.rich.plain() == base.text


def test_raw_id_zero_choice_keeps_exact_whitespace():
    base = Transcript(
        "use  state here",
        [WordHyp("use", 0, 0.4, 0.4), WordHyp("state", 0.4, 1, 0.4), WordHyp("here", 1, 2, 1)],
    )
    ctx = ContextBundle([Term("useState", ipa="juz")])
    phones = PhoneSeq([Phone("j", 0, 0.3), Phone("u", 0.3, 0.6), Phone("z", 0.6, 1)])
    result = decode(
        base,
        phones,
        ctx,
        g2p=lambda _: "",
        chat_fn=lambda *a, **k: SimpleNamespace(
            text='{"choices":[{"span_id":0,"candidate_id":0}]}'
        ),
    )
    assert result.plain() == base.text


def test_actual_app_pipeline_accepts_decoder_wrapper_without_generation():
    base, ctx, _rich = lexical()
    asr = SimpleNamespace(transcribe=lambda audio, ctx: base)

    def decoder(transcript, phones, ctx, model):
        return decode(
            transcript,
            phones,
            ctx,
            model=model,
            chat_fn=lambda *a, **k: pytest.fail("absent phones must not call LLM"),
        )

    pipeline = Pipeline(
        asr, decoder=decoder, options=PipelineOptions(), use_gpu_lock=False, auto_context=False
    )
    result = pipeline.transcribe(np.zeros(16000, dtype=np.float32), 16000, ctx=ctx)
    assert result.text == base.text


def test_app_rescore_wrapper_accepts_new_tag_and_only_beam_text():
    base = Transcript("heard", nbest=[("heard", -0.1), ("other", -0.2)])

    def chat(messages, **kwargs):
        assert kwargs["tag"] == "decoder-real" and kwargs["budget_usd"] == 4
        return SimpleNamespace(text='{"scores":[{"id":0,"score":0},{"id":1,"score":1}]}')

    result = rescore(base, tag="decoder-real", budget_usd=4, chat_fn=chat)
    assert result.text in {text for text, _ in base.nbest}
