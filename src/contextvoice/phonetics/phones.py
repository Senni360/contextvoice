"""IPA token normalization and a small, explicit articulatory feature model."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from functools import lru_cache

from contextvoice.types import Phone, PhoneSeq

# (place, manner, voicing); place is categorical, not a numeric distance.
_CONSONANTS: dict[str, tuple[str, str, int]] = {}
for _place, _manner, _unvoiced, _voiced in (
    ("bilabial", "stop", "p", "b"),
    ("alveolar", "stop", "t", "d"),
    ("velar", "stop", "k", "ɡ"),
    ("palatal", "stop", "c", "ɟ"),
    ("retroflex", "stop", "ʈ", "ɖ"),
    ("labiodental", "fricative", "f", "v"),
    ("dental", "fricative", "θ", "ð"),
    ("alveolar", "fricative", "s", "z"),
    ("postalveolar", "fricative", "ʃ", "ʒ"),
    ("palatal", "fricative", "ç", "ʝ"),
    ("velar", "fricative", "x", "ɣ"),
    ("uvular", "fricative", "χ", "ʁ"),
    ("postalveolar", "affricate", "tʃ", "dʒ"),
    ("alveolar", "affricate", "ts", "dz"),
    ("palatal", "affricate", "tɕ", "dʑ"),
):
    _CONSONANTS[_unvoiced] = (_place, _manner, 0)
    _CONSONANTS[_voiced] = (_place, _manner, 1)
_CONSONANTS.update(
    {
        "m": ("bilabial", "nasal", 1),
        "n": ("alveolar", "nasal", 1),
        "ŋ": ("velar", "nasal", 1),
        "ɲ": ("palatal", "nasal", 1),
        "l": ("alveolar", "lateral", 1),
        "ɫ": ("alveolar", "lateral", 1),
        "r": ("alveolar", "rhotic", 1),
        "ɹ": ("alveolar", "rhotic", 1),
        "ɾ": ("alveolar", "tap", 1),
        "j": ("palatal", "approximant", 1),
        "w": ("labiovelar", "approximant", 1),
        "ʋ": ("labiodental", "approximant", 1),
        "h": ("glottal", "fricative", 0),
        "ʔ": ("glottal", "stop", 0),
    }
)
# (height 0=close..3=open, backness 0=front..2=back, rounded)
_VOWELS = {
    "i": (0, 0, 0),
    "y": (0, 0, 1),
    "ɪ": (0.5, 0, 0),
    "ʏ": (0.5, 0, 1),
    "e": (1, 0, 0),
    "ø": (1, 0, 1),
    "ɛ": (2, 0, 0),
    "œ": (2, 0, 1),
    "æ": (2.5, 0, 0),
    "a": (3, 0, 0),
    "ɑ": (3, 2, 0),
    "ɒ": (3, 2, 1),
    "ɔ": (2, 2, 1),
    "o": (1, 2, 1),
    "ʊ": (0.5, 2, 1),
    "u": (0, 2, 1),
    "ɯ": (0, 2, 0),
    "ɨ": (0, 1, 0),
    "ʉ": (0, 1, 1),
    "ɵ": (1, 1, 1),
    "ə": (1.5, 1, 0),
    "ɚ": (1.5, 1, 0),
    "ɜ": (2, 1, 0),
    "ɝ": (2, 1, 0),
    "ʌ": (2, 2, 0),
    "ɐ": (2.5, 1, 0),
    "ᵻ": (0.5, 1, 0),
}
_MULTI = sorted(
    {"tʃ", "dʒ", "ts", "dz", "tɕ", "dʑ", "aɪ", "aʊ", "eɪ", "oʊ", "əʊ", "ɔɪ", "iə", "eə", "ʊə"},
    key=len,
    reverse=True,
)
_MODIFIERS = "ːˑʰʲʷˤ"


def _clean(symbol: str) -> str:
    return unicodedata.normalize("NFD", symbol).translate(
        str.maketrans(
            {
                "g": "ɡ",
                ":": "ː",
                "ˈ": None,
                "ˌ": None,
                "͡": None,
                "͜": None,
            }
        )
    )


def tokenize_ipa(ipa: str) -> tuple[str, ...]:
    """Accept compact or space-separated IPA; retain phone length and diacritics.

    Spaces supplied by G2P/model are authoritative phone boundaries. Compact
    input uses a small English-oriented affricate/diphthong inventory.
    """
    out: list[str] = []
    for chunk in _clean(ipa).replace("|", " ").split():
        i = 0
        while i < len(chunk):
            if chunk[i] in ',.;!?/[](){}"':
                i += 1
                continue
            if unicodedata.combining(chunk[i]) or chunk[i] in _MODIFIERS:
                if out:
                    out[-1] += chunk[i]
                i += 1
                continue
            symbol = next((p for p in _MULTI if chunk.startswith(p, i)), chunk[i])
            i += len(symbol)
            while i < len(chunk) and (unicodedata.combining(chunk[i]) or chunk[i] in _MODIFIERS):
                symbol += chunk[i]
                i += 1
            out.append(symbol)
    return tuple(out)


def phone_symbols(value: str | PhoneSeq | Iterable[str | Phone]) -> tuple[str, ...]:
    """Normalize all accepted public inputs to the same elementary phone units."""
    if isinstance(value, str):
        return tokenize_ipa(value)
    if isinstance(value, PhoneSeq):
        value = value.phones
    return tuple(
        p for item in value for p in tokenize_ipa(item.symbol if isinstance(item, Phone) else item)
    )


@lru_cache(maxsize=8192)
def substitution_cost(a: str, b: str) -> float:
    """Feature-weighted cost in [0, 1]; unsupported symbols cost one edit."""
    a, b = _clean(a), _clean(b)
    if a == b:
        return 0.0
    base_a = "".join(c for c in a if not unicodedata.combining(c) and c not in _MODIFIERS)
    base_b = "".join(c for c in b if not unicodedata.combining(c) and c not in _MODIFIERS)
    modifiers = 0.12 if a != base_a or b != base_b else 0.0
    if base_a == base_b:
        return 0.12
    ca, cb = _CONSONANTS.get(base_a), _CONSONANTS.get(base_b)
    if ca and cb:
        return min(
            1.0,
            modifiers + 0.4 * (ca[0] != cb[0]) + 0.4 * (ca[1] != cb[1]) + 0.2 * (ca[2] != cb[2]),
        )
    va, vb = _VOWELS.get(base_a), _VOWELS.get(base_b)
    if va and vb:
        return min(
            1.0,
            modifiers
            + 0.45 * abs(va[0] - vb[0]) / 3
            + 0.35 * abs(va[1] - vb[1]) / 2
            + 0.2 * (va[2] != vb[2]),
        )
    # Compare the trajectories of diphthongs without treating them as consonants.
    if len(base_a) == len(base_b) == 2 and all(c in _VOWELS for c in base_a + base_b):
        return min(
            1.0, modifiers + sum(substitution_cost(x, y) for x, y in zip(base_a, base_b)) / 2
        )
    return 1.0


def phone_distance(
    a: str | PhoneSeq | Iterable[str | Phone],
    b: str | PhoneSeq | Iterable[str | Phone],
    *,
    normalized: bool = True,
) -> float:
    """Weighted Levenshtein distance; normalized by the longer phone sequence.

    Insertions/deletions cost 1, substitutions use articulatory features. The
    normalized result is in [0, 1], with 0 meaning identical phones.
    """
    aa, bb = phone_symbols(a), phone_symbols(b)
    row = [float(i) for i in range(len(bb) + 1)]
    for i, x in enumerate(aa, 1):
        nxt = [float(i)]
        for j, y in enumerate(bb, 1):
            nxt.append(min(row[j] + 1, nxt[j - 1] + 1, row[j - 1] + substitution_cost(x, y)))
        row = nxt
    return row[-1] / max(len(aa), len(bb), 1) if normalized else row[-1]
