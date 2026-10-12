"""Finite-state contextual token boosting, independent of an ASR backend."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field


@dataclass
class _Node:
    children: dict[int, "_Node"] = field(default_factory=dict)
    potential: float = 0.0
    reward: float = 0.0


class PrefixTrieBias:
    """Potential-shaped phrase reward: delta = completion + new_phi - old_phi.

    Partial token matches get bounded lookahead bonuses. Aborting a match cancels
    those bonuses. Completing a phrase earns its weighted total reward. Replaying
    a bounded history makes this stateless and safe for beam reordering.
    Shared/overlapping term rewards use max, not a sum across duplicate entries.
    """

    def __init__(self, phrases: Iterable[tuple[Sequence[int], float]], *, strength: float = 2.0):
        if not math.isfinite(strength) or not 0 <= strength <= 10:
            raise ValueError("strength must be in [0,10]")
        self.root = _Node()
        self.max_length = 0
        for tokens, weight in phrases:
            tokens = tuple(tokens)
            if not tokens:
                continue
            if any(type(t) is not int or t < 0 for t in tokens):
                raise ValueError("token ids must be nonnegative integers")
            if not math.isfinite(weight) or not 0 <= weight <= 4:
                raise ValueError("term weight must be in [0,4]")
            reward = strength * weight
            node = self.root
            self.max_length = max(self.max_length, len(tokens))
            for depth, token in enumerate(tokens, 1):
                node = node.children.setdefault(token, _Node())
                # Completed leaves have no outstanding partial-match potential.
                if depth < len(tokens):
                    node.potential = max(node.potential, reward * depth / len(tokens))
            node.reward = max(node.reward, reward)

    def _states(self, history: Sequence[int]) -> list[_Node]:
        states = []
        tail = history[-self.max_length:] if self.max_length else []
        for token in tail:
            states = [node.children[token] for node in [self.root, *states]
                      if token in node.children]
        return states

    def adjustments(self, history: Sequence[int]) -> tuple[float, dict[int, float]]:
        """Return common offset plus sparse extras for the next text-token logits."""
        states = self._states(history)
        old_phi = max((n.potential for n in states), default=0.0)
        next_tokens = set(self.root.children)
        for node in states:
            next_tokens.update(node.children)
        extras = {}
        for token in next_tokens:
            next_nodes = [n.children[token] for n in [self.root, *states]
                          if token in n.children]
            phi = max((n.potential for n in next_nodes), default=0.0)
            reward = max((n.reward for n in next_nodes), default=0.0)
            extras[token] = phi + reward
        return -old_phi, extras

    def sequence_bonus(self, tokens: Sequence[int]) -> float:
        """Diagnostic accumulated pre-softmax deltas (not a sequence log-probability)."""
        total = 0.0
        for index, token in enumerate(tokens):
            offset, extras = self.adjustments(tokens[:index])
            total += offset + extras.get(token, 0)
        return total

    @classmethod
    def from_context(cls, ctx, tokenizer, *, strength: float = 2.0, max_terms: int = 96):
        """Encode written identifiers both at utterance start and after a space.

        Text token IDs must be below tokenizer.eot (Whisper's text/special boundary).
        Spoken forms are for acoustic matching; the bias rewards written spellings.
        """
        if max_terms < 1:
            raise ValueError("max_terms must be positive")
        phrases = []
        for term in ctx.top_terms(max_terms):
            if not term.text.strip() or len(term.text) > 160:
                continue
            weight = max(0.0, min(4.0, term.weight)) if math.isfinite(term.weight) else 0.0
            for spelling in (term.text.strip(), " " + term.text.strip()):
                encoded = tuple(tokenizer.encode(spelling))
                if encoded and all(type(t) is int and 0 <= t < tokenizer.eot for t in encoded):
                    phrases.append((encoded, weight))
        return cls(phrases, strength=strength)


class TokenBiasFilter:
    """Duck-typed OpenAI Whisper LogitFilter for NumPy or Torch rank-2 arrays.

    Insert before timestamp rules, after suppression rules. Never resurrects -inf
    masks and never modifies special tokens. Prompt/control tokens before
    sample_begin are excluded. Full beam histories are read on every step.
    """

    def __init__(self, trie: PrefixTrieBias, *, sample_begin: int, text_token_limit: int):
        if sample_begin < 0 or text_token_limit <= 0:
            raise ValueError("invalid decoding token boundaries")
        self.trie = trie
        self.sample_begin, self.text_token_limit = sample_begin, text_token_limit

    def apply(self, logits, tokens) -> None:
        if len(logits.shape) != 2 or len(tokens.shape) != 2:
            raise ValueError("logits and tokens must be rank 2")
        if logits.shape[0] != tokens.shape[0] or self.text_token_limit > logits.shape[1]:
            raise ValueError("incompatible logit/token shape")
        for row, history in enumerate(tokens.tolist()):
            generated = history[self.sample_begin:]
            offset, extras = self.trie.adjustments(generated)
            logits[row, :self.text_token_limit] += offset
            for token, value in extras.items():
                if token < self.text_token_limit:
                    logits[row, token] += value
