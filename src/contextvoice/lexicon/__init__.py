"""Lexicon helpers for candidate generation.

Dutch-accent keys live in this package. ``spoken_forms`` and ``sound_distance``
are owned by ``w/s3-c-spoken``; plug the accent keys in as documented in
``docs/ideas/g-dutch.md``.
"""

from .dutch_accent import (
    accent_index_keys,
    accent_variants,
    expand_for_sound_index,
    normalize_dutch_inflection,
)

__all__ = [
    "accent_index_keys",
    "accent_variants",
    "expand_for_sound_index",
    "normalize_dutch_inflection",
]
