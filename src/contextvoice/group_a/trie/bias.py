"""Potential-shaped shallow fusion, applied AFTER acoustic log-softmax.

The trie is stateless across calls: beam histories, never row indices, determine
ancestry. Completion pays only at a following word boundary (including EOS).
Outstanding prefix potential is refunded on abandonment and EOS. Duplicate or
overlapping spellings ending at the same position pay the maximum, not a sum.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Phrase:
    tokens: tuple[int, ...]
    weight: float = 1.0
    start_only: bool = False


@dataclass
class Node:
    children: dict[int, Node] = field(default_factory=dict)
    potential: float = 0.0
    completion: float = 0.0


class PrefixTrie:
    def __init__(self, phrases: Iterable[Phrase], *, completion: float, prefix: float):
        if any(not math.isfinite(v) or not 0 <= v <= 10 for v in (completion, prefix)):
            raise ValueError("bonuses must be finite and in [0, 10]")
        self.root, self.start_root = Node(), Node()
        self.max_length = 0
        for phrase in phrases:
            if not phrase.tokens:
                continue
            if any(type(t) is not int or t < 0 for t in phrase.tokens):
                raise ValueError("invalid text token IDs")
            if not math.isfinite(phrase.weight) or not 0 <= phrase.weight <= 4:
                raise ValueError("invalid phrase weight")
            node = self.start_root if phrase.start_only else self.root
            self.max_length = max(self.max_length, len(phrase.tokens))
            for depth, token in enumerate(phrase.tokens, 1):
                node = node.children.setdefault(token, Node())
                node.potential = max(
                    node.potential, prefix * phrase.weight * depth / len(phrase.tokens)
                )
            node.completion = max(node.completion, completion * phrase.weight)

    def states(self, history: Sequence[int]) -> list[Node]:
        states: list[Node] = []
        begin = max(0, len(history) - self.max_length)
        for position in range(begin, len(history)):
            token = history[position]
            roots = [self.root, *states]
            if position == 0:
                roots.append(self.start_root)
            states = [n.children[token] for n in roots if token in n.children]
        return states

    def adjustments(self, history: Sequence[int]) -> tuple[float, float, dict[int, float]]:
        states = self.states(history)
        old = max((n.potential for n in states), default=0.0)
        pending = max((n.completion for n in states), default=0.0)
        roots = [self.root, *states]
        if not history:
            roots.append(self.start_root)
        next_tokens = {t for n in roots for t in n.children}
        extras = {
            t: max(n.children[t].potential for n in roots if t in n.children) for t in next_tokens
        }
        return -old, pending, extras

    def delta(
        self, history: Sequence[int], token: int, *, boundary: bool, eos: bool = False
    ) -> float:
        offset, pending, extras = self.adjustments(history)
        return offset + (pending if boundary or eos else 0) + (0 if eos else extras.get(token, 0))

    def sequence_bonus(self, tokens: Sequence[int], boundaries: set[int], eos: int) -> float:
        return sum(
            self.delta(tokens[:i], token, boundary=token in boundaries, eos=token == eos)
            for i, token in enumerate(tokens)
        )

    @classmethod
    def from_context(
        cls, context, tokenizer, *, completion: float, prefix: float, max_terms: int = 64
    ):
        if not 1 <= max_terms <= 512:
            raise ValueError("max_terms must be in [1, 512]")
        from contextvoice.context.collector import spoken_forms

        terms = sorted(
            context.get("terms", []), key=lambda t: (-float(t.get("weight", 1)), t["text"])
        )[:max_terms]
        phrases = []
        forms_count = 0
        for term in terms:
            # No references, current transcript, or target_terms enter this method.
            forms = list(
                dict.fromkeys(
                    [term["text"], *term.get("spoken_forms", []), *spoken_forms(term["text"])]
                )
            )[:13]
            for form in forms:
                if not isinstance(form, str) or not form.strip() or len(form) > 160:
                    continue
                forms_count += 1
                for spelling, start_only in ((form.strip(), True), (" " + form.strip(), False)):
                    ids = tuple(tokenizer.encode(spelling))
                    if ids and all(type(t) is int and 0 <= t < tokenizer.eot for t in ids):
                        phrases.append(Phrase(ids, start_only=start_only))
        trie = cls(phrases, completion=completion, prefix=prefix)
        trie.form_count = forms_count
        return trie


class TrieLogitsProcessor:
    """HF beam-only processor. Caller must set renormalize_logits=False.

    Acoustic probabilities stay normalized BEFORE fusion; the fused score is
    log P_ASR + cumulative completion reward + temporary prefix potential.
    Fused values are search scores, never calibrated ASR log probabilities.
    """

    def __init__(
        self,
        trie: PrefixTrie,
        *,
        sample_begin: int,
        eos: int,
        boundary_tokens: Iterable[int],
        deadline: float | None = None,
    ):
        if sample_begin < 1 or eos < 0:
            raise ValueError("invalid generation boundaries")
        self.trie, self.sample_begin, self.eos = trie, sample_begin, eos
        self.boundaries = tuple(sorted(set(boundary_tokens) | {eos}))
        self.deadline = deadline

    def __call__(self, input_ids, scores):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("decode deadline")
        if input_ids.ndim != 2 or scores.ndim != 2 or len(input_ids) != len(scores):
            raise ValueError("invalid beam tensor shapes")
        out = scores.clone()
        for row, history in enumerate(input_ids.tolist()):
            offset, pending, extras = self.trie.adjustments(history[self.sample_begin :])
            out[row] += offset  # Includes EOS and special tokens: exact refund.
            if pending:
                out[row, self.boundaries] += pending
            for token, potential in extras.items():
                if token != self.eos:
                    out[row, token] += potential
        return out


def boundary_ids(tokenizer) -> list[int]:
    """A completed spelling must end at an actual following word boundary."""
    return [
        token
        for token in range(tokenizer.eot)
        if (text := tokenizer.decode([token]))
        and not (text[0].isalnum() or text[0] == "_")
        and text[0] != "\ufffd"
    ]
