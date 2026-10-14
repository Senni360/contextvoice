import math

import pytest

from contextvoice.group_a.trie.bias import Phrase, PrefixTrie, TrieLogitsProcessor


def test_prefix_abandonment_and_eos_refund():
    trie = PrefixTrie([Phrase((1, 2, 3))], completion=3, prefix=2)
    assert trie.sequence_bonus([1, 2, 7, 9], {7}, 9) == pytest.approx(0)
    assert trie.sequence_bonus([1, 2, 9], set(), 9) == pytest.approx(0)
    assert trie.sequence_bonus([1, 2, 3, 9], set(), 9) == pytest.approx(3)


def test_completion_requires_boundary_no_substring_reward():
    trie = PrefixTrie([Phrase((1, 2))], completion=4, prefix=2)
    assert trie.sequence_bonus([1, 2, 3, 9], {7}, 9) == 0
    assert trie.sequence_bonus([1, 2, 7, 9], {7}, 9) == 4


def test_duplicates_and_shared_prefix():
    trie = PrefixTrie([Phrase((1, 2)), Phrase((1, 2)), Phrase((1, 3))], completion=3, prefix=1)
    assert trie.sequence_bonus([1, 2, 7, 1, 3, 9], {7}, 9) == 6


def test_start_only_does_not_match_inside_utterance():
    trie = PrefixTrie([Phrase((1, 2), start_only=True)], completion=3, prefix=2)
    assert trie.sequence_bonus([7, 1, 2, 9], {7}, 9) == 0
    assert trie.sequence_bonus([1, 2, 9], {7}, 9) == 3


def test_canonical_and_spoken_context_only():
    class Tokenizer:
        eot = 1000

        def encode(self, text):
            return [ord(c) for c in text]

    context = {
        "terms": [{"text": "useState", "spoken_forms": ["use state"]}],
        "target_terms": ["SECRET_REFERENCE_TERM"],
    }
    trie = PrefixTrie.from_context(context, Tokenizer(), completion=3, prefix=1)
    assert trie.form_count == 2
    assert trie.sequence_bonus([*map(ord, "useState"), 1000], set(), 1000) == pytest.approx(3)
    assert trie.sequence_bonus([*map(ord, "use state"), 1000], {32}, 1000) == pytest.approx(3)


@pytest.mark.parametrize("completion,prefix", [(math.nan, 0), (0, -1), (11, 0)])
def test_reject_invalid_bonus(completion, prefix):
    with pytest.raises(ValueError):
        PrefixTrie([], completion=completion, prefix=prefix)


def test_beam_reordering_masks_and_post_softmax_identity():
    import torch

    trie = PrefixTrie([Phrase((1, 2))], completion=3, prefix=2)
    processor = TrieLogitsProcessor(trie, sample_begin=1, eos=9, boundary_tokens=[7])
    histories = torch.tensor([[8, 1], [8, 4]])
    acoustic = torch.arange(20, dtype=torch.float32).reshape(2, 10).log_softmax(-1)
    acoustic[:, 5] = -torch.inf
    out = processor(histories, acoustic)
    assert torch.equal(out.flip(0), processor(histories.flip(0), acoustic.flip(0)))
    assert torch.isneginf(out[:, 5]).all()
    assert out[0, 9] == acoustic[0, 9] - 1
    assert out[0, 2] == acoustic[0, 2] + 1
    assert torch.equal(processor(histories, acoustic), out)  # No mutable row-state.
    assert torch.equal(
        acoustic[:, 0],
        torch.tensor([0.0, 10.0]).sub(
            torch.logsumexp(torch.arange(20, dtype=torch.float32).reshape(2, 10), -1)
        ),
    )


def test_zero_fusion_is_exact_identity():
    import torch

    trie = PrefixTrie([Phrase((1, 2))], completion=0, prefix=0)
    processor = TrieLogitsProcessor(trie, sample_begin=1, eos=9, boundary_tokens=[7])
    scores = torch.randn(2, 10).log_softmax(-1)
    assert torch.equal(scores, processor(torch.tensor([[8, 1], [8, 4]]), scores))


def test_fusion_search_score_telescopes_without_renormalizing():
    # Two abandoned prefix steps and EOS leave exactly the acoustic sum.
    trie = PrefixTrie([Phrase((1, 2, 3))], completion=4, prefix=3)
    tokens = [1, 2, 9]
    acoustic = [-1.1, -2.4, -0.1]
    fused = sum(
        p + trie.delta(tokens[:i], t, boundary=t == 9, eos=t == 9)
        for i, (p, t) in enumerate(zip(acoustic, tokens))
    )
    assert fused == pytest.approx(sum(acoustic))
