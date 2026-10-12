"""Offline acceptance cases: fake timed phones, no GPU/native G2P/network."""

import math
import re
from dataclasses import asdict, replace

import pytest

from contextvoice.fusion import FusionConfig, fuse, fuse_no_phones
from contextvoice.types import (
    ContextBundle,
    Phone,
    PhoneSeq,
    RichTranscript,
    Term,
    Transcript,
    WordHyp,
)


def transcript(text, confidence=0.25):
    words = [
        WordHyp(m.group(), float(i), float(i + 1), confidence)
        for i, m in enumerate(re.finditer(r"\S+", text))
    ]
    return Transcript(text, words, engine="fake")


def phones(ipa="k l ɔ d", start=0.0, end=1.0, confidence=0.95):
    symbols = ipa.split()
    width = (end - start) / len(symbols)
    return PhoneSeq(
        [
            Phone(s, start + i * width, start + (i + 1) * width, confidence)
            for i, s in enumerate(symbols)
        ],
        engine="fake",
    )


def g2p(text):
    return {
        "cloud": "k l aʊ d",
        "claude": "k l ɔ d",
        "clod": "k l ɔ d",
        "clawed": "k l ɔ d",
        "auth provider": "ɔ θ p r ə v aɪ d ə",
        "off provider": "ɔ f p r ə v aɪ d ə",
        "assistant": "ə s ɪ s t ə n t",
        "asistent": "ə z ɪ z t ə n t",
    }.get(text.casefold(), "")


def claude(weight=1.0):
    return Term("Claude", ["claude"], weight=weight, kind="proper_noun", ipa="k l ɔ d")


def candidates(rich):
    return [c for s in rich.spans for c in s.candidates if c.term is not None]


def test_phonetic_correction_requires_timed_evidence_and_preserves_punctuation():
    base = transcript("Ask cloud, please.\n")
    audio = phones(start=1, end=2)
    rich = fuse(
        base,
        audio,
        ContextBundle([claude()]),
        g2p=g2p,
        config=FusionConfig(mode="identifier_dictation"),
    )
    assert isinstance(rich, RichTranscript)
    assert rich.base is base and rich.phones is audio
    assert rich.plain() == "Ask Claude, please.\n"
    changed = next(s for s in rich.spans if s.best == "Claude")
    assert (changed.heard, changed.start, changed.end) == ("cloud", 1, 2)
    assert changed.candidates[0].source == "phonetic"
    assert changed.candidates[1].text == "cloud"
    assert rich.annotated().endswith(", please.\n")
    assert '[[heard "cloud" | Claude ' in rich.annotated()


def test_multiword_acoustic_match():
    base = transcript("rename off provider, please.")
    term = Term("AuthProvider", ["auth provider"], kind="identifier")
    rich = fuse(base, phones("ɔ θ p r ə v aɪ d ə", 1, 3), ContextBundle([term]), g2p=g2p)
    assert rich.plain() == "rename AuthProvider, please."
    span = next(s for s in rich.spans if s.best == "AuthProvider")
    assert (span.start, span.end) == (1, 3)


def test_exact_mapping_at_high_confidence_without_phones():
    base = transcript('  Please, "use state"!\n', confidence=1.0)
    ctx = ContextBundle([Term("useState", ["use state"], kind="identifier")])
    rich = fuse(base, None, ctx, config=FusionConfig(mode="identifier_dictation"))
    assert rich.plain() == '  Please, "useState"!\n'
    assert candidates(rich)[0].source == "context"
    assert "useState" in rich.annotated()


def test_explicit_ablation_is_distinct_from_phonetic_method():
    base, ctx = transcript("cloud"), ContextBundle([claude()])
    assert (
        fuse(base, phones(), ctx, g2p=g2p, config=FusionConfig(mode="identifier_dictation")).plain()
        == "Claude"
    )
    ablation = fuse_no_phones(base, ctx)
    assert ablation.plain() == "cloud" and ablation.phones is None
    assert not candidates(ablation)
    assert fuse(base, None, ctx, g2p=g2p).plain() == "cloud"


def test_ablation_exact_mapping_and_asr_only_config():
    base = Transcript("use state")
    ctx = ContextBundle([Term("useState", ["use state"])])
    assert (
        fuse_no_phones(base, ctx, config=FusionConfig(mode="identifier_dictation")).plain()
        == "useState"
    )
    assert fuse_no_phones(base, ctx, config=FusionConfig(exact_mappings=False)).plain() == base.text


@pytest.mark.parametrize("confidence", [0.66, 0.9, 1.0, math.nan, -0.1, 1.1])
def test_high_or_unknown_asr_confidence_blocks_acoustic_changes(confidence):
    base = transcript("cloud", confidence)
    rich = fuse(base, phones(), ContextBundle([claude()]), g2p=g2p)
    assert rich.plain() == "cloud" and not candidates(rich)


def test_unrelated_context_cannot_win_even_with_matching_phones_and_huge_weight():
    base = transcript("bring lunch")
    term = Term("AuthProvider", ["auth provider"], weight=100000, ipa="k l ɔ d")
    rich = fuse(base, phones(end=2), ContextBundle([term]), g2p=g2p)
    assert rich.plain() == base.text and not candidates(rich)


@pytest.mark.parametrize("weight", [0.0, 0.1, -1.0, math.nan, math.inf])
def test_irrelevant_or_invalid_term_weights_do_not_trigger_mapping(weight):
    base = transcript("use state")
    ctx = ContextBundle([Term("useState", ["use state"], weight)])
    assert fuse_no_phones(base, ctx).plain() == base.text


def test_homophone_is_an_alternative_without_unsupported_correction():
    rich = fuse(transcript("clawed!"), phones(), ContextBundle([claude()]), g2p=g2p)
    assert rich.plain() == "clawed!"
    span = next(s for s in rich.spans if s.ambiguous)
    assert span.best == "clawed"
    assert span.candidates[1].text == "Claude"
    assert span.candidates[1].source == "phonetic"


@pytest.mark.parametrize("weight", [1.0, 10000.0])
def test_ambiguous_phonetic_terms_preserve_asr_even_with_context_weight(weight):
    ctx = ContextBundle([claude(), Term("Claud", ["clod"], weight, ipa="k l ɔ d")])
    rich = fuse(transcript("cloud."), phones(), ctx, g2p=g2p)
    assert rich.plain() == "cloud."
    assert {c.text for c in candidates(rich)} == {"Claude", "Claud"}
    assert rich.annotated().endswith("]].")


def test_shared_exact_form_remains_ambiguous_and_context_order_independent():
    terms = [
        Term("AuthProvider", ["auth provider"], 1),
        Term("auth_provider", ["auth provider"], 1000),
    ]
    base = transcript("auth provider")
    one = fuse_no_phones(base, ContextBundle(terms))
    two = fuse_no_phones(base, ContextBundle(list(reversed(terms))))
    assert one.plain() == base.text
    assert one.annotated() == two.annotated()
    assert len(candidates(one)) == 2


def test_term_cap_does_not_hide_exact_mapping_ambiguity():
    ctx = ContextBundle([Term("One", ["shared form"], 2), Term("Two", ["shared form"], 1)])
    rich = fuse_no_phones(transcript("shared form"), ctx, config=FusionConfig(max_terms=1))
    assert rich.plain() == "shared form"
    assert {c.text for c in candidates(rich)} == {"One", "Two"}


def test_acoustic_candidate_cap_fails_closed_on_unsearched_plausible_terms():
    ctx = ContextBundle([claude(), Term("Claud", ["clod"], ipa="k l ɔ d")])
    rich = fuse(transcript("cloud"), phones(), ctx, g2p=g2p, config=FusionConfig(max_terms=1))
    assert rich.plain() == "cloud"
    assert len(candidates(rich)) == 1


def test_overlapping_exact_replacements_prefer_whole_phrase():
    ctx = ContextBundle([Term("Provider", ["provider"]), Term("AuthProvider", ["auth provider"])])
    rich = fuse_no_phones(transcript("auth provider and provider"), ctx)
    assert rich.plain() == "AuthProvider and provider"
    assert [c.text for c in candidates(rich)] == ["AuthProvider", "Provider"]


def test_ambiguous_whole_phrase_blocks_shorter_exact_replacement():
    ctx = ContextBundle(
        [
            Term("Provider", ["provider"]),
            Term("AuthProvider", ["auth provider"]),
            Term("AuthService", ["auth provider"]),
        ]
    )
    rich = fuse_no_phones(transcript("auth provider"), ctx)
    assert rich.plain() == "auth provider"
    assert {c.text for c in candidates(rich)} == {"AuthProvider", "AuthService"}


def test_repeated_terms_are_replaced_once_per_occurrence():
    ctx = ContextBundle([Term("useState", ["use state"])])
    assert (
        fuse_no_phones(
            Transcript("use state, use state."),
            ctx,
            config=FusionConfig(mode="identifier_dictation"),
        ).plain()
        == "useState, useState."
    )


@pytest.mark.parametrize(
    "text", ["use, state", "use. state", "use\nstate", "use-state", "use/state"]
)
def test_multiword_match_cannot_swallow_punctuation_or_line_boundaries(text):
    ctx = ContextBundle([Term("useState", ["use state"])])
    assert fuse_no_phones(Transcript(text), ctx).plain() == text


@pytest.mark.parametrize("text", ["auth provider.tsx", "src/provider", "auth_provider"])
def test_partial_identifier_rewrite_cannot_duplicate_extension_or_corrupt_path(text):
    ctx = ContextBundle(
        [Term("AuthProvider.tsx", ["auth provider"]), Term("Provider", ["provider"])]
    )
    assert fuse_no_phones(Transcript(text), ctx).plain() == text


def test_already_correct_terms_are_protected_including_subspans():
    text = "useState(), AuthProvider.tsx, auth provider."
    ctx = ContextBundle(
        [
            Term("useState", ["use state"]),
            Term("AuthProvider.tsx"),
            Term("auth provider", ["auth provider"]),
            Term("Provider", ["provider"]),
        ]
    )
    assert fuse_no_phones(transcript(text), ctx).plain() == text


def test_duplicate_terms_and_spoken_forms_do_not_create_ambiguity():
    ctx = ContextBundle(
        [
            Term("useState", ["use state", "use state"], 1),
            Term("useState", ["use state", "state hook"], 2),
        ]
    )
    rich = fuse_no_phones(Transcript("use state; state hook"), ctx)
    assert rich.plain() == "use state; state hook"
    assert len(candidates(rich)) == 2


def test_acoustic_matching_requires_word_alignment():
    ctx = ContextBundle([claude()])
    assert fuse(Transcript("cloud"), phones(), ctx, g2p=g2p).plain() == "cloud"
    bad = Transcript("cloud", [WordHyp("something else", 0, 1, 0.1)])
    assert not candidates(fuse(bad, phones(), ctx, g2p=g2p))


def test_phrase_wordhyp_cannot_lend_audio_to_a_partial_span():
    base = Transcript("cloud please", [WordHyp("cloud please", 0, 2, 0.1)])
    assert not candidates(fuse(base, phones(end=2), ContextBundle([claude()]), g2p=g2p))


@pytest.mark.parametrize("start,end", [(-1, 1), (1, 1), (2, 1), (math.nan, 1), (0, math.inf)])
def test_invalid_word_timestamps_disable_acoustic_matches(start, end):
    base = Transcript("cloud", [WordHyp("cloud", start, end, 0.1)])
    assert not candidates(fuse(base, phones(), ContextBundle([claude()]), g2p=g2p))


def test_phones_from_neighboring_word_do_not_match():
    base = transcript("cloud please")
    assert not candidates(fuse(base, phones(start=1, end=2), ContextBundle([claude()]), g2p=g2p))


@pytest.mark.parametrize(
    "audio",
    [
        PhoneSeq(),
        phones("k"),
        phones(end=0.4),
        phones(confidence=0.1),
        phones(confidence=math.nan),
        phones("sil sp <pad> <blank>"),
    ],
)
def test_insufficient_phone_evidence_is_rejected(audio):
    rich = fuse(transcript("cloud"), audio, ContextBundle([claude()]), g2p=g2p)
    assert rich.plain() == "cloud" and not candidates(rich)


def test_coverage_uses_union_not_sum_of_overlapping_phone_intervals():
    audio = PhoneSeq([Phone(s, 0, 0.3) for s in "klɔd"])
    assert not candidates(fuse(transcript("cloud"), audio, ContextBundle([claude()]), g2p=g2p))


def test_wrong_phonemes_cannot_trigger_a_lexically_plausible_term():
    rich = fuse(transcript("cloud"), phones("b a n ə n ə"), ContextBundle([claude()]), g2p=g2p)
    assert rich.plain() == "cloud" and not candidates(rich)


def test_missing_baseline_g2p_keeps_candidate_as_alternative():
    rich = fuse(transcript("cloud"), phones(), ContextBundle([claude()]), g2p=lambda _: "")
    assert rich.plain() == "cloud"
    assert candidates(rich)[0].text == "Claude"


def test_cached_ipa_applies_only_to_main_spoken_form():
    term = Term("Claude", ["claude", "assistant"], ipa="k l ɔ d")
    rich = fuse(
        transcript("asistent"),
        phones("ə s ɪ s t ə n t"),
        ContextBundle([term]),
        g2p=g2p,
        config=FusionConfig(mode="identifier_dictation"),
    )
    assert rich.plain() == "Claude"


def test_uncached_spoken_form_uses_injected_g2p():
    term = replace(claude(), ipa=None)
    assert (
        fuse(
            transcript("cloud"),
            phones(),
            ContextBundle([term]),
            g2p=g2p,
            config=FusionConfig(mode="identifier_dictation"),
        ).plain()
        == "Claude"
    )


def test_injected_distance_is_used_and_must_be_normalized():
    calls = []

    def distance(left, right):
        calls.append((left, right))
        return 0.0 if left == right else 0.5

    rich = fuse(
        transcript("cloud"),
        phones(),
        ContextBundle([claude()]),
        g2p=g2p,
        distance=distance,
        config=FusionConfig(mode="identifier_dictation"),
    )
    assert rich.plain() == "Claude" and len(calls) >= 2


@pytest.mark.parametrize("value", [-1.0, 1.1, math.nan])
def test_invalid_injected_distance_is_an_explicit_error(value):
    with pytest.raises(ValueError, match="normalized"):
        fuse(
            transcript("cloud"),
            phones(),
            ContextBundle([claude()]),
            g2p=g2p,
            distance=lambda _a, _b: value,
        )


@pytest.mark.parametrize(
    "config",
    [
        FusionConfig(max_asr_confidence=0.1),
        FusionConfig(min_replace_score=0.99),
        FusionConfig(min_acoustic_gain=0.99),
    ],
)
def test_thresholds_can_make_acoustic_policy_more_conservative(config):
    rich = fuse(transcript("cloud"), phones(), ContextBundle([claude()]), g2p=g2p, config=config)
    assert rich.plain() == "cloud"


@pytest.mark.parametrize("text", ["", " \t\n", "  Keep  ALL, punctuation!?\n", "αβγ🙂\n"])
def test_empty_context_is_lossless(text):
    rich = fuse(transcript(text), phones(), ContextBundle())
    assert rich.plain() == text and rich.annotated() == text
    assert "".join(s.heard for s in rich.spans) == text


def test_unchanged_asr_span_keeps_valid_timing_and_confidence():
    rich = fuse(transcript("hello world", confidence=0.3), None, None)
    assert (rich.spans[0].start, rich.spans[0].end) == (0, 2)
    assert rich.spans[0].candidates[0].score == 0.3


def test_inputs_are_not_mutated_and_spans_partition_original_text():
    base, audio, ctx = (
        transcript("  cloud, then use state!\n"),
        phones(),
        ContextBundle(
            [
                claude(),
                Term("useState", ["use state"]),
            ]
        ),
    )
    before = asdict(base), asdict(audio), asdict(ctx)
    rich = fuse(base, audio, ctx, g2p=g2p)
    assert rich.plain() == "  cloud, then use state!\n"
    assert "".join(span.heard for span in rich.spans) == base.text
    assert before == (asdict(base), asdict(audio), asdict(ctx))
    assert all(0 <= c.score <= 1 for s in rich.spans for c in s.candidates)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_terms": 0},
        {"min_phone_coverage": 2},
        {"ambiguity_margin": math.nan},
        {"min_term_weight": -1},
        {"max_word_count_delta": -1},
        {"max_span_words": 1.5},
        {"min_candidate_score": 0.9, "min_replace_score": 0.8},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        FusionConfig(**kwargs)
