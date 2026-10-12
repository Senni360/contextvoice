"""Lazy adapters for the separately owned phonetics module.

Injected distance functions must return a normalized distance in [0, 1].
Default G2P failure disables acoustic replacements rather than inventing IPA.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable
from importlib import import_module

G2P = Callable[[str], str]
PhoneDistance = Callable[[str, str], float]


def _compact(ipa: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFC", ipa) if not c.isspace() and c not in "ˈˌ|/[]"
    ).replace("g", "ɡ")


def fallback_phone_distance(a: str, b: str) -> float:
    """Strict normalized IPA character edit distance, not a G2P approximation.

    This dependency-free fallback is intentionally less permissive than the
    phonetics worker's articulatory distance. Prefer that backend when present.
    """
    aa, bb = _compact(a), _compact(b)
    row = list(range(len(bb) + 1))
    for i, left in enumerate(aa, 1):
        nxt = [i]
        for j, right in enumerate(bb, 1):
            nxt.append(min(row[j] + 1, nxt[j - 1] + 1, row[j - 1] + (left != right)))
        row = nxt
    return row[-1] / max(len(aa), len(bb), 1)


class PhoneticsAdapter:
    """One-call cache around injected or lazily discovered phonetic functions."""

    def __init__(self, g2p: G2P | None = None, distance: PhoneDistance | None = None):
        self._g2p = g2p
        self._distance = distance
        self._injected_g2p = g2p is not None
        self._loaded = False
        self._cache: dict[str, str | None] = {}

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if self._g2p is not None and self._distance is not None:
            return
        try:
            module = import_module("contextvoice.phonetics")
        except ImportError:
            return
        if self._g2p is None:
            self._g2p = getattr(module, "g2p", None)
        if self._distance is None:
            self._distance = getattr(module, "phone_distance", None)

    def ipa(self, text: str) -> str | None:
        if text in self._cache:
            return self._cache[text]
        self._load()
        result = None
        if self._g2p is not None:
            try:
                value = self._g2p(text)
            except (ImportError, OSError, RuntimeError):
                if self._injected_g2p:
                    raise
                # Missing local eSpeak/backend: keep exact mappings functional.
                self._g2p = None
            else:
                if not isinstance(value, str):
                    raise TypeError("g2p must return an IPA string")
                result = value if _compact(value) else None
        self._cache[text] = result
        return result

    def distance(self, a: str, b: str) -> float:
        self._load()
        value = float((self._distance or fallback_phone_distance)(a, b))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("phone distance must be finite and normalized to [0, 1]")
        return value
