"""Third independent review: fixtures test contracts, never measured audio gains."""

import json
import subprocess
import sys
import textwrap
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from contextvoice.decoder import ConstrainedSpanDecoder
from contextvoice.decoder.spans import _observed
from contextvoice.fusion import FusionConfig, fuse
from contextvoice.fusion.result import FusedTranscript
from contextvoice.phonetics.engine import decode_ctc
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Span, Term, Transcript, WordHyp

from .test_review_regressions import context, engine, phones, select_alternative


@pytest.mark.parametrize("accepted", [False, True])
@pytest.mark.parametrize("reply", ["invalid", "error", "heard", "missing_phones"])
def test_mixed_fusion_order_survives_abstention_or_invalid_schema(accepted, reply):
    source = Transcript(
        '  "use state"; user!\n',
        [
            WordHyp('"use', 0, 0.5, 0.2),
            WordHyp('state";', 0.5, 1, 0.2),
            WordHyp("user!", 1, 2, 0.2),
        ],
    )
    evidence = PhoneSeq(phones().phones + phones(1, 2).phones)
    rich = fuse(
        source,
        evidence,
        context(),
        config=FusionConfig(mode="identifier_dictation" if accepted else "conservative"),
        g2p=lambda _: "j u z s t eɪ t",
    )
    # Always include a separate heard-first request so schema/error handling runs
    # even when the first exact span has already been accepted by fusion.
    tail = rich.spans[-1]
    from contextvoice.types import Candidate

    rich.spans[-1] = Span(
        tail.heard,
        1,
        2,
        [Candidate(tail.heard, 0.2), Candidate("useState", 0.9, term=context().terms[0])],
    )
    before = asdict(rich)
    calls = []

    def chat(messages, **kwargs):
        calls.append(messages)
        if reply == "error":
            raise TimeoutError("fixture timeout")
        if reply == "invalid":
            return SimpleNamespace(text='{"choices":[]}')
        spans = json.loads(messages[-1]["content"])["spans"]
        return SimpleNamespace(
            text=json.dumps(
                {"choices": [{"span_id": s["span_id"], "candidate_id": 0} for s in spans]}
            )
        )

    if reply == "missing_phones":
        rich.phones = None
        before = asdict(rich)
    result = engine(chat).decode(rich, context())
    assert asdict(rich) == before
    assert isinstance(result.rich, FusedTranscript)
    assert result.rich.plain() == rich.plain()
    assert [s.heard for s in result.rich.spans] == [s.heard for s in rich.spans]
    assert [[c.text for c in s.candidates] for s in result.rich.spans] == [
        [c.text for c in s.candidates] for s in rich.spans
    ]
    assert bool(calls) == (reply != "missing_phones")
    assert result.rich.spans[0].candidates is not rich.spans[0].candidates


@pytest.mark.parametrize(
    "spoken,written", [("use state", "useState"), ("click house", "ClickHouse")]
)
def test_new_ambiguous_formatting_aliases_stay_heard_first(spoken, written):
    source = Transcript(f"Do not {spoken}; keep the ordinary phrase!")
    ctx = ContextBundle([Term(written, [spoken], weight=1e12)])
    rich = fuse(source, None, ctx)
    assert rich.plain() == source.text
    assert any(s.ambiguous for s in rich.spans)
    result = engine(lambda *a, **k: pytest.fail("no acoustic evidence")).decode(rich, ctx)
    assert result.rich.annotated() == rich.annotated()


def test_complete_repeated_words_keep_high_confidence_occurrence_and_offsets():
    source = Transcript(
        '  use "use state", now!\n',
        [
            WordHyp("use", 0, 0.5, 0.99),
            WordHyp('"use', 0.5, 1, 0.2),
            WordHyp('state",', 1, 1.5, 0.2),
            WordHyp("now!", 1.5, 2, 0.99),
        ],
    )
    result = engine().transcribe(source, phones(0.5, 1.5), context())
    assert result.status == "selected"
    assert result.rich.plain() == '  use "useState", now!\n'
    assert "".join(s.heard for s in result.rich.spans) == source.text


def test_ctc_blank_runs_and_frame_resolution_cannot_be_counted_as_coverage():
    import numpy as np

    ids = [0, 1, 0, 1, 0, 2, 0, 0, 0, 0]
    logits = np.full((10, 3), -10.0)
    logits[np.arange(10), ids] = 10
    seq = decode_ctc(
        logits,
        {0: "<blank>", 1: "j", 2: "u"},
        blank_id=0,
        frame_stride=0.02,
        duration=0.2,
    )
    assert [p.symbol for p in seq.phones] == ["j", "j", "u"]
    assert sum(p.end - p.start for p in seq.phones) == pytest.approx(0.06)
    assert _observed(Span("user", 0, 0.2), seq, 0.45, 0.50) is None
    assert _observed(Span("user", 0, 0.2), seq, 0.45, 0.15) == "j j u"


def test_duplicate_overlapping_phones_cannot_inflate_union_coverage():
    seq = PhoneSeq([Phone("j", 0.1, 0.2, 0.9)] * 7)
    assert _observed(Span("user", 0, 1), seq, 0.45, 0.50) is None
    source = Transcript("user", [WordHyp("user", 0, 1, 0.2)])
    assert engine().transcribe(source, seq, context()).rich.plain() == source.text


def test_cached_pronunciation_survives_missing_optional_g2p():
    def unavailable(_):
        raise ImportError("fixture: optional phonemizer unavailable")

    source = Transcript("user", [WordHyp("user", 0, 1, 0.2)])
    result = ConstrainedSpanDecoder(chat_fn=select_alternative, g2p=unavailable).transcribe(
        source, phones(), context()
    )
    assert result.rich.plain() == "useState"


def test_decoder_import_and_abstention_without_optional_acoustic_packages():
    code = textwrap.dedent("""
        import importlib.abc
        import sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {
                    "torch", "whisper", "ctranslate2", "transformers", "onnxruntime",
                    "faster_whisper", "phonemizer",
                }:
                    raise ImportError("fixture: optional package blocked")
        sys.meta_path.insert(0, Block())
        from contextvoice.decoder import ConstrainedSpanDecoder
        from contextvoice.decoder.ct2_adapter import CTranslate2NBestAdapter
        from contextvoice.decoder.whisper_adapter import WhisperLogitsAdapter
        from contextvoice.fusion import fuse
        from contextvoice.types import ContextBundle, Term, Transcript
        CTranslate2NBestAdapter("tiny.en")
        WhisperLogitsAdapter("tiny.en", device="cpu")
        source = Transcript('  "use state"!')
        ctx = ContextBundle([Term("useState", ["use state"])])
        rich = fuse(source, None, ctx)
        def no_chat(*args, **kwargs):
            raise AssertionError("no client calls permitted")
        result = ConstrainedSpanDecoder(chat_fn=no_chat).decode(rich, ctx)
        assert result.rich.plain() == source.text
        assert result.rich.annotated() == rich.annotated()
        assert result.status == "abstained:no_admissible_choices"
    """)
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.xfail(
    strict=True, reason="R8: raw grouping admits deleting acoustically present negation"
)
def test_raw_group_cannot_remove_covered_negation():
    source = Transcript(
        "not use state",
        [
            WordHyp("not", 0, 0.3, 0.2),
            WordHyp("use", 0.3, 0.65, 0.2),
            WordHyp("state", 0.65, 1, 0.2),
        ],
    )
    symbols = ["n", "ɑ", "t", "j", "u", "z", "s", "t", "eɪ", "t"]
    evidence = PhoneSeq([Phone(s, i / 10, (i + 1) / 10, 0.9) for i, s in enumerate(symbols)])
    result = engine().transcribe(source, evidence, context())
    assert result.rich.plain().startswith("not ")


@pytest.mark.xfail(strict=True, reason="R9: selected raw group deletes internal punctuation")
def test_raw_choice_cannot_swallow_internal_clause_separator():
    source = Transcript(
        '"use; state"', [WordHyp('"use;', 0, 0.5, 0.2), WordHyp('state"', 0.5, 1, 0.2)]
    )
    result = engine().transcribe(source, phones(), context())
    assert ";" in result.rich.plain()
    assert result.rich.plain().startswith('"') and result.rich.plain().endswith('"')
