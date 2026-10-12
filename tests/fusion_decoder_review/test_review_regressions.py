"""Offline production-path reproductions; strict xfails track reviewed defects.

Phones are injected test evidence, never claimed to be recognized audio.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.app.pipeline import Pipeline, PipelineOptions, _ClassDecoder
from contextvoice.decoder import ConstrainedSpanDecoder, decode
from contextvoice.fusion import fuse
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp


def select_alternative(messages, **kwargs):
    payload = json.loads(messages[-1]["content"])
    return SimpleNamespace(
        text=json.dumps(
            {"choices": [{"span_id": s["span_id"], "candidate_id": 1} for s in payload["spans"]]}
        )
    )


def engine(chat_fn=select_alternative):
    return ConstrainedSpanDecoder(chat_fn=chat_fn, g2p=lambda _: "")


def phones(start=0, end=1):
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


@pytest.mark.xfail(strict=True, reason="R1: decoder abstention rolls back accepted exact fusion")
def test_decoder_preserves_exact_fusion_without_phones():
    rich = fuse(Transcript('Edit: "use state"!'), None, context())
    assert rich.plain() == 'Edit: "useState"!'
    result = engine().decode(rich, context())
    assert result.status == "abstained:no_admissible_choices"
    assert result.rich.plain() == rich.plain()


@pytest.mark.xfail(strict=True, reason="R1: default app decode rolls back fusion on no-phone input")
def test_app_default_decoder_preserves_exact_fusion(monkeypatch):
    from contextvoice.app import pipeline as app

    monkeypatch.setattr(app, "_application_chat", select_alternative)
    source = Transcript("rename use state")
    pipeline = Pipeline(
        SimpleNamespace(transcribe=lambda audio, ctx: source),
        fusion=fuse,
        decoder=_ClassDecoder("decode"),
        options=PipelineOptions(),
        use_gpu_lock=False,
    )
    result = pipeline.transcribe(np.zeros(1600, dtype=np.float32), ctx=context())
    assert result.stage_status["decoder"] == "abstained:no_admissible_choices"
    assert result.text == "rename useState"


@pytest.mark.xfail(
    strict=True, reason="R2: callable app decoder receives base Transcript instead of rich"
)
def test_app_public_decode_callable_receives_fusion_candidates():
    source = Transcript("rename use state")
    rich = fuse(source, None, context())
    seen = []

    def decoder(transcript, phones, ctx, model):
        seen.append(transcript)
        return decode(transcript, phones, ctx, model=model, chat_fn=select_alternative)

    pipeline = Pipeline(
        SimpleNamespace(transcribe=lambda audio, ctx: source),
        fusion=lambda *args: rich,
        decoder=decoder,
        use_gpu_lock=False,
    )
    pipeline.transcribe(np.zeros(1600, dtype=np.float32), ctx=context())
    assert seen == [rich]


@pytest.mark.xfail(
    strict=True, reason="R3: selected raw spans swallow punctuation/normalize whitespace"
)
def test_raw_choice_preserves_quotes_comma_and_layout():
    source = Transcript(
        '  "use state",  now!\n',
        [
            WordHyp('"use', 0, 0.5, 0.2),
            WordHyp('state",', 0.5, 1, 0.2),
            WordHyp("now!", 1, 1.5, 0.99),
        ],
    )
    result = engine().transcribe(source, phones(), context())
    assert result.status == "selected"
    assert result.rich.plain() == '  "useState",  now!\n'


@pytest.mark.xfail(
    strict=True, reason="R4: repeated-word subsequence alignment licenses deleting untimed text"
)
def test_missing_repeated_word_alignment_abstains():
    source = Transcript(
        "use use state", [WordHyp("use", 0.5, 1, 0.2), WordHyp("state", 1, 1.5, 0.2)]
    )
    result = engine().transcribe(source, phones(0.5, 1.5), context())
    assert result.rich.plain() == source.text


@pytest.mark.xfail(
    strict=True, reason="R5: tiny phone coverage licenses whole grouped-word deletion"
)
def test_phone_evidence_must_cover_each_word():
    source = Transcript(
        "delete user please",
        [WordHyp("delete", 0, 1, 0.2), WordHyp("user", 1, 2, 0.2), WordHyp("please", 2, 3, 0.2)],
    )
    result = engine().transcribe(source, phones(1.1, 1.2), context())
    assert result.rich.plain() == source.text


@pytest.mark.parametrize("bad_start,bad_end", [(-1, 1), (0.6, 0.4)])
@pytest.mark.xfail(strict=True, reason="R6: decoder accepts negative/reversed phone intervals")
def test_invalid_phone_intervals_cannot_authorize_choices(bad_start, bad_end):
    source = Transcript("user", [WordHyp("user", 0, 1, 0.2)])
    invalid = PhoneSeq(
        [Phone(symbol, bad_start, bad_end, 0.9) for symbol in ["j", "u", "z", "s", "t", "eɪ", "t"]]
    )
    result = engine().transcribe(source, invalid, context())
    assert result.rich.plain() == source.text


@pytest.mark.parametrize(
    "reply",
    [
        '{"choices":[{"span_id":0,"candidate_id":NaN}]}',
        '{"choices":[{"span_id":0,"candidate_id":true}]}',
        '{"choices":[{"span_id":0,"candidate_id":2}]}',
        '{"choices":[{"span_id":0,"candidate_id":1,"text":"invented"}]}',
        '{"choices":[{"span_id":0,"candidate_id":0,"candidate_id":1}]}',
        '{"choices":[]}',
        '```json\n{"choices":[{"span_id":0,"candidate_id":1}]}\n```',
    ],
)
def test_invalid_choice_batch_retains_exact_base(reply):
    source = Transcript("user!", [WordHyp("user!", 0, 1, 0.2)])
    result = engine(lambda *a, **kw: SimpleNamespace(text=reply)).transcribe(
        source, phones(), context()
    )
    assert result.status.startswith("fallback:")
    assert result.rich.plain() == source.text


def test_unknown_confidence_blocks_acoustic_generation():
    source = Transcript("user", [WordHyp("user", 0, 1, 1.0)])
    result = engine().transcribe(source, phones(), context())
    assert result.status == "abstained:no_admissible_choices"
    assert result.rich.plain() == source.text


def test_fusion_rejects_repeated_word_alignment_mismatch():
    source = Transcript(
        "use use state", [WordHyp("use", 0.5, 1, 0.2), WordHyp("state", 1, 1.5, 0.2)]
    )
    from contextvoice.fusion import FusionConfig

    rich = fuse(
        source,
        phones(0.5, 1.5),
        context(),
        config=FusionConfig(exact_mappings=False),
        g2p=lambda _: "j u",
    )
    assert rich.plain() == source.text
    assert not any(span.ambiguous for span in rich.spans)
