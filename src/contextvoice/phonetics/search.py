"""Reusable pronunciation trie with weighted fuzzy term/span alignment."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term

from .g2p import g2p
from .phones import phone_symbols, substitution_cost, tokenize_ipa


@dataclass(frozen=True)
class PhoneMatch:
    term: Term
    score: float
    distance: float
    ipa: str
    phone_start: int  # inclusive original PhoneSeq index
    phone_end: int  # exclusive original PhoneSeq index
    start: float | None = None  # seconds, available with timed input
    end: float | None = None

    @property
    def text(self) -> str:
        return self.term.text


@dataclass
class _Node:
    children: dict[str, _Node] = field(default_factory=dict)
    entries: list[tuple[Term, str]] = field(default_factory=list)
    max_depth: int = 0


class PhoneLexicon:
    """Prepare once, search repeatedly; does not mutate the supplied Terms.

    Term.ipa is used for its primary pronunciation when supplied. Additional
    spoken_forms are also indexed, allowing alternate pronunciations. Build
    from prephonemized Terms for an entirely offline, native-library-free path.
    """

    def __init__(self, terms: Iterable[Term] | ContextBundle, *, language: str = "en-us"):
        self.root = _Node()
        self.term_count = 0
        self.pronunciation_count = 0
        if isinstance(terms, ContextBundle):
            terms = terms.terms
        for term in terms:
            self.term_count += 1
            forms = term.spoken_forms or [term.text]
            ipas = [term.ipa] if term.ipa else [g2p(forms[0], language)]
            ipas.extend(g2p(form, language) for form in forms[1:])
            seen: set[tuple[str, ...]] = set()
            for ipa in ipas:
                symbols = phone_symbols(ipa)
                if not symbols or symbols in seen:
                    continue
                seen.add(symbols)
                self.pronunciation_count += 1
                node = self.root
                node.max_depth = max(node.max_depth, len(symbols))
                for symbol in symbols:
                    node = node.children.setdefault(symbol, _Node())
                    node.max_depth = max(node.max_depth, len(symbols))
                node.entries.append((term, " ".join(symbols)))

    def search(self, phones, **kwargs) -> list[PhoneMatch]:
        return search(phones, self, **kwargs)


def search(
    phones: str | PhoneSeq | Iterable[str | Phone],
    terms: PhoneLexicon | Iterable[Term] | ContextBundle,
    *,
    top_k: int = 5,
    max_distance: float = 0.45,
    substring: bool = False,
) -> list[PhoneMatch]:
    """Rank lexicon terms against a supplied phone span.

    By default the entire input is aligned, using phone_distance normalization.
    substring=True finds each term's best contiguous span inside an utterance;
    its edit cost is normalized by term length. One best match per written term
    is returned. score=1-distance is a similarity, not a calibrated probability.
    Relevance weight breaks ties only. Reuse PhoneLexicon to avoid repeated G2P.
    """
    if not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if not math.isfinite(max_distance) or not 0 <= max_distance <= 1:
        raise ValueError("max_distance must be in [0, 1]")
    if top_k == 0:
        return []
    timed: list[Phone] | None = None
    original: list[int] = []
    if isinstance(phones, PhoneSeq):
        timed = phones.phones
    elif not isinstance(phones, str):
        phones = list(phones)
        if phones and all(isinstance(p, Phone) for p in phones):
            timed = phones
    if timed is not None:
        query: list[str] = []
        for i, phone in enumerate(timed):
            symbols = tokenize_ipa(phone.symbol)
            query.extend(symbols)
            original.extend([i] * len(symbols))
        qq = tuple(query)
    else:
        qq = phone_symbols(phones)
        original = list(range(len(qq)))
    if not qq:
        return []
    lexicon = terms if isinstance(terms, PhoneLexicon) else PhoneLexicon(terms)
    n = len(qq)
    # Cost lookup is shared for every trie prefix, not recomputed per candidate.
    costs: dict[str, list[float]] = {}
    best: dict[str, PhoneMatch] = {}
    row = [0.0] * (n + 1) if substring else [float(i) for i in range(n + 1)]
    starts = list(range(n + 1)) if substring else [0] * (n + 1)
    stack = [(lexicon.root, 0, row, starts)]
    while stack:
        parent, depth, previous, previous_starts = stack.pop()
        for symbol, node in parent.children.items():
            d = depth + 1
            subs = costs.get(symbol)
            if subs is None:
                subs = costs[symbol] = [substitution_cost(symbol, q) for q in qq]
            current = [float(d)]
            if substring:
                current_starts = [0]
                for j in range(1, n + 1):
                    # Same (cost, latest start) ordering without three tuples per cell.
                    cost = previous[j - 1] + subs[j - 1]
                    start = previous_starts[j - 1]
                    deletion, deletion_start = previous[j] + 1, previous_starts[j]
                    if deletion < cost or (deletion == cost and deletion_start > start):
                        cost, start = deletion, deletion_start
                    insertion, insertion_start = current[j - 1] + 1, current_starts[j - 1]
                    if insertion < cost or (insertion == cost and insertion_start > start):
                        cost, start = insertion, insertion_start
                    current.append(cost)
                    current_starts.append(start)
            else:
                # Whole-span alignments always start at zero; no path tracking needed.
                current_starts = starts
                for j in range(1, n + 1):
                    current.append(
                        min(previous[j - 1] + subs[j - 1], previous[j] + 1, current[-1] + 1)
                    )
            if node.entries:
                endpoints = range(1, n + 1) if substring else [n]
                endpoint = min(endpoints, key=lambda j: (current[j], j))
                begin = current_starts[endpoint]
                denom = d if substring else max(d, n)
                distance = min(1.0, current[endpoint] / denom)
                if begin < endpoint and distance <= max_distance:
                    first, last = original[begin], original[endpoint - 1]
                    for term, ipa in node.entries:
                        match = PhoneMatch(
                            term,
                            1.0 - distance,
                            distance,
                            ipa,
                            first,
                            last + 1,
                            timed[first].start if timed else None,
                            timed[last].end if timed else None,
                        )
                        old = best.get(term.text)
                        if old is None or (match.distance, -term.weight) < (
                            old.distance,
                            -old.term.weight,
                        ):
                            best[term.text] = match
            # Admissible pruning: future rows cannot lower the minimum edit cost;
            # the longest descendant gives an upper bound on its denominator.
            if node.children and min(current) <= max_distance * max(
                node.max_depth, 0 if substring else n
            ):
                stack.append((node, d, current, current_starts))
    return sorted(best.values(), key=lambda m: (m.distance, -m.term.weight, m.text))[:top_k]
