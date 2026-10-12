"""App wrappers and merged phonetics/fusion contracts, entirely offline."""

import json
from types import SimpleNamespace

from contextvoice.decoder import decode, rescore
from contextvoice.fusion.result import FusedTranscript
from contextvoice.phonetics import phone_distance
from contextvoice.types import Candidate, ContextBundle, Phone, PhoneSeq, Span, Term, Transcript


def test_app_rescore_returns_shared_transcript():
    source = Transcript("use state", nbest=[("use state", -0.1), ("useState", -0.2)])

    def chat(messages, **kwargs):
        return SimpleNamespace(
            text=json.dumps({"scores": [{"id": 0, "score": 0}, {"id": 1, "score": 1}]})
        )

    result = rescore(source, ContextBundle(), chat_fn=chat)
    assert isinstance(result, Transcript)
    assert result.text == "useState"


def test_app_decode_returns_rich_and_preserves_fusion_lossless_rendering():
    term = Term("useState", ipa="j uː z s t eɪ t")
    phones = PhoneSeq(
        [Phone(symbol, i / 10, (i + 1) / 10, 0.9) for i, symbol in enumerate(term.ipa.split())]
    )
    rich = FusedTranscript(
        [
            Span("Edit: ", 0, 0, [Candidate("Edit: ", 1)]),
            Span(
                "use state",
                0,
                1,
                [Candidate("use state", 0.4), Candidate("useState", 0.9, term=term)],
            ),
            Span("!", 1, 1, [Candidate("!", 1)]),
        ],
        base=Transcript("Edit: use state!"),
        phones=phones,
    )

    def chat(messages, **kwargs):
        return SimpleNamespace(text='{"choices":[{"span_id":1,"candidate_id":1}]}')

    result = decode(
        rich, ctx=ContextBundle([term]), distance=phone_distance, g2p=lambda _: "", chat_fn=chat
    )
    assert isinstance(result, FusedTranscript)
    assert result.plain() == "Edit: useState!"
    assert rich.plain() == "Edit: use state!"


def test_raw_wrapper_without_phones_preserves_baseline():
    source = Transcript("Edit index.ts!")
    result = decode(source, None, ContextBundle(), chat_fn=lambda *a, **k: None)
    assert result.plain() == source.text and result.base is source
