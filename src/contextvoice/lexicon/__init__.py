"""Spoken-form generation and fast sound-alike lookup (no G2P / models)."""

from .phonetic_index import SoundAlikeIndex, sound_distance
from .spoken import spoken_forms

__all__ = ["SoundAlikeIndex", "sound_distance", "spoken_forms"]
