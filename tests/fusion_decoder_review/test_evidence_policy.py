"""False-insertion and logits evidence policies, entirely offline."""

from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.decoder import NBestRescorer, PrefixTrieBias, TokenBiasFilter
from contextvoice.fusion import FusionConfig, fuse, fuse_no_phones
from contextvoice.fusion.adapters import fallback_phone_distance
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term, Transcript, WordHyp


@pytest.mark.parametrize(
    "text,term,spoken,prob",
    [
        ("The small cloud moved across the sky.", "Claude", "cloud", 0.9834185242652893),
        ("the soup tasted rich after cooking.", "Rich", "rich", 1.0),
        ("Ask the provider about the phone service.", "Provider", "provider", 1.0),
    ],
)
@pytest.mark.xfail(
    strict=True, reason="R7: unique exact mappings insert context into negative speech"
)
def test_recorded_negative_word_does_not_force_context_spelling(text, term, spoken, prob):
    # Texts come from controls-nbest.jsonl; cloud probability is its actual ASR value.
    # The other two use the contract's maximum/unknown confidence to expose the policy.
    words = [WordHyp(word, i, i + 1, prob) for i, word in enumerate(text.split())]
    ctx = ContextBundle([Term(term, [spoken])])
    assert fuse_no_phones(Transcript(text, words), ctx).plain() == text


def test_explicit_asr_only_ablation_preserves_negative_control():
    source = Transcript("The small cloud moved across the sky.")
    ctx = ContextBundle([Term("Claude", ["cloud"], weight=1e12)])
    assert (
        fuse_no_phones(source, ctx, config=FusionConfig(exact_mappings=False)).plain()
        == source.text
    )


def test_phrase_collision_retains_heard_even_with_large_weight_gap():
    source = Transcript("  use state!\n")
    ctx = ContextBundle(
        [Term("useState", ["use state"], weight=1e12), Term("UseState", ["use state"], weight=0.5)]
    )
    rich = fuse_no_phones(source, ctx)
    assert rich.plain() == source.text
    assert "".join(s.heard for s in rich.spans) == source.text
    assert {c.text for s in rich.spans for c in s.candidates} >= {
        "useState",
        "UseState",
        "use state",
    }


def test_large_weight_cannot_bypass_bad_acoustic_evidence():
    source = Transcript("off provider", [WordHyp("off", 0, 1, 0.1), WordHyp("provider", 1, 2, 0.1)])
    ctx = ContextBundle([Term("AuthProvider", ["auth provider"], weight=1e12, ipa="a b")])
    evidence = PhoneSeq([Phone("x", 0, 1, 0.99), Phone("y", 1, 2, 0.99)])
    rich = fuse(source, evidence, ctx, g2p=lambda _: "a b", distance=fallback_phone_distance)
    assert rich.plain() == source.text
    assert not any(s.ambiguous for s in rich.spans)


def log_probability(logits, token):
    shifted = logits - np.max(logits)
    return float(shifted[token] - np.log(np.exp(shifted).sum()))


def test_trie_abandonment_cancels_delta_but_not_normalized_probability():
    trie = PrefixTrieBias([([1, 2], 1)], strength=4)
    hook = TokenBiasFilter(trie, sample_begin=0, text_token_limit=5)
    before = np.zeros((1, 6))
    after = np.zeros((1, 6))
    hook.apply(before, np.empty((1, 0), dtype=np.int64))
    hook.apply(after, np.array([[1]]))
    assert trie.sequence_bonus([1, 3]) == 0
    biased = log_probability(before[0], 1) + log_probability(after[0], 3)
    unbiased = -2 * np.log(6)
    # Executable limitation: zero accumulated logits deltas != unchanged log probability.
    assert biased == pytest.approx(-4.7986918861406895)
    assert unbiased == pytest.approx(-3.58351893845611)


def test_partial_trie_makes_end_token_more_likely_than_unrelated_text():
    hook = TokenBiasFilter(
        PrefixTrieBias([([1, 2], 1)], strength=4), sample_begin=0, text_token_limit=5
    )
    logits = np.zeros((1, 6))
    hook.apply(logits, np.array([[1]]))
    assert logits[0, 5] == 0  # end/control token stays unchanged
    assert logits[0, 3] == -2  # abandoned text continuation is penalized
    assert np.exp(logits[0, 5] - logits[0, 3]) == pytest.approx(np.exp(2))


def test_nbest_llm_can_only_select_existing_strings_and_clears_alignment():
    source = Transcript(
        "cloud", [WordHyp("cloud", 0, 1, 0.2)], nbest=[("cloud", -0.1), ("Claude", -0.2)]
    )
    result = NBestRescorer(
        chat_fn=lambda *a, **kw: SimpleNamespace(
            text='{"scores":[{"id":0,"score":0},{"id":1,"score":1}]}'
        )
    ).rescore(source, ContextBundle([Term("InventedMissingTerm", weight=1e12)]))
    assert result.transcript.text == "Claude"
    assert result.transcript.words == []
    assert result.transcript.text in {text for text, _ in source.nbest}
    assert source.words and source.text == "cloud"
