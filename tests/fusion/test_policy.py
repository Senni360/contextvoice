"""Regression evidence for conservative defaults, with authored phone fixtures."""

import pytest

from contextvoice.fusion import FusionConfig, fuse, fuse_no_phones
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp


@pytest.mark.parametrize(
    "text,written,spoken",
    [
        ("The small cloud moved across the sky.", "Claude", "cloud"),
        ("the soup tasted rich after cooking.", "Rich", "rich"),
        ("Ask the provider about the phone service.", "Provider", "provider"),
        ("The contract includes a clause.", "Clause", "clause"),
        ("  react to the news!\n", "React", "react"),
        ("Open a cloud account.", "cloudAccount", "cloud"),
        ("Please use state preferences for the map display.", "useState", "use state"),
        ("On the map, click house number 2.", "ClickHouse", "click house"),
        ("the soup tasted rich after cooking.", "RICH", "rich"),
    ],
)
def test_ordinary_aliases_remain_lossless_suggestions(text, written, spoken):
    base = Transcript(text)
    term = Term(written, [spoken], weight=1e12, kind="identifier")
    rich = fuse_no_phones(base, ContextBundle([term]))
    assert rich.plain() == text
    assert "".join(s.heard for s in rich.spans) == text
    span = next(s for s in rich.spans if s.ambiguous)
    assert span.candidates[0].source == "asr"
    assert span.candidates[0].text == span.heard
    assert span.candidates[1].term is term
    assert f'[[heard "{span.heard}" | {span.heard} ' in rich.annotated()


@pytest.mark.parametrize(
    "spoken,written",
    [
        ("set state", "setState"),
        ("auth provider", "AuthProvider"),
        ("auth provider", "auth_provider"),
        ("auth provider underscore test", "auth_provider_test"),
        ("auth provider dot t s x", "AuthProvider.tsx"),
        ("src slash api dot p y", "src/api.py"),
        ("a p i", "API"),
    ],
)
def test_clear_code_format_restoration_still_accepted(spoken, written):
    base = Transcript(f'  "{spoken}"!\n')
    rich = fuse_no_phones(base, ContextBundle([Term(written, [spoken])]))
    assert rich.plain() == f'  "{written}"!\n'
    span = next(s for s in rich.spans if s.ambiguous)
    assert span.candidates[0].source == "context"
    assert span.candidates[0].text == written
    assert span.candidates[1].text == spoken


def test_file_alias_cannot_invent_missing_extension():
    base = Transcript("auth provider")
    rich = fuse_no_phones(base, ContextBundle([Term("AuthProvider.tsx", [base.text])]))
    assert rich.plain() == base.text
    assert rich.spans[0].candidates[0].source == "asr"


def test_phrase_risk_list_is_configurable_without_disabling_other_restoration():
    ctx = ContextBundle(
        [
            Term("useState", ["use state"]),
            Term("auth_provider", ["auth provider"]),
        ]
    )
    base = Transcript("use state; auth provider")
    assert fuse_no_phones(base, ctx).plain() == "use state; auth_provider"
    assert (
        fuse_no_phones(
            base,
            ctx,
            config=FusionConfig(ambiguous_spoken_forms=()),
        ).plain()
        == "useState; auth_provider"
    )


@pytest.mark.parametrize("forms", [["use state"], ("",), (1,), "use state"])
def test_invalid_phrase_risk_list_rejected(forms):
    with pytest.raises(ValueError, match="ambiguous_spoken_forms"):
        FusionConfig(ambiguous_spoken_forms=forms)


def test_explicit_identifier_mode_accepts_unique_alias_but_not_collision():
    config = FusionConfig(mode="identifier_dictation")
    term = Term("Claude", ["cloud"])
    base = Transcript("cloud")
    assert fuse_no_phones(base, ContextBundle([term]), config=config).plain() == "Claude"
    ctx = ContextBundle([term, Term("Cloud", ["cloud"], weight=1e12)])
    assert fuse_no_phones(base, ctx, config=config).plain() == "cloud"


def test_occurrence_scoped_semantic_evidence_does_not_change_other_occurrence():
    base = Transcript("  cloud, then cloud!\n")
    term = Term("Claude", ["cloud"])
    calls = []

    def evidence(source, start, end, candidate):
        assert source is base and candidate is term
        assert source.text[start:end] == "cloud"
        calls.append((start, end))
        return start == 14  # authored independent intent for this occurrence only

    rich = fuse_no_phones(base, ContextBundle([term]), alias_evidence=evidence)
    assert rich.plain() == "  cloud, then Claude!\n"
    assert calls == [(2, 7), (14, 19)]


def test_invalid_semantic_callback_does_not_silently_authorize():
    with pytest.raises(TypeError, match="return bool"):
        fuse_no_phones(
            Transcript("cloud"),
            ContextBundle([Term("Claude", ["cloud"])]),
            alias_evidence=lambda *args: "yes",
        )


@pytest.mark.parametrize("mode", ["conservative", "identifier_dictation"])
def test_identical_phones_cannot_prove_homophone_choice(mode):
    base = Transcript("cue", [WordHyp("cue", 0, 1, 0.1)])
    audio = PhoneSeq([Phone("k", 0, 0.5, 0.99), Phone("ju", 0.5, 1, 0.99)])
    term = Term("Queue", ["queue"], ipa="k ju")
    rich = fuse(
        base,
        audio,
        ContextBundle([term]),
        config=FusionConfig(mode=mode, min_acoustic_gain=0),
        g2p=lambda _: "k ju",
    )
    assert rich.plain() == "cue"
    assert rich.spans[0].candidates[0].source == "asr"
    assert rich.spans[0].candidates[1].text == "Queue"


def test_acoustic_gain_alone_does_not_override_ordinary_alias_guard():
    base = Transcript("cloud", [WordHyp("cloud", 0, 1, 0.1)])
    audio = PhoneSeq([Phone("k", 0, 0.5, 0.99), Phone("lod", 0.5, 1, 0.99)])
    term = Term("Claude", ["claude"], ipa="k lod")
    g2p = lambda text: "k loud" if text == "cloud" else "k lod"
    conservative = fuse(base, audio, ContextBundle([term]), g2p=g2p)
    assert conservative.plain() == "cloud"
    explicit = fuse(
        base,
        audio,
        ContextBundle([term]),
        g2p=g2p,
        config=FusionConfig(mode="identifier_dictation"),
    )
    assert explicit.plain() == "Claude"


@pytest.mark.parametrize("mode", ["", "automatic", None, True])
def test_invalid_policy_mode_rejected(mode):
    with pytest.raises(ValueError, match="mode"):
        FusionConfig(mode=mode)
