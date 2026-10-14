"""Experimental local Whisper prefix-trie shallow fusion (disabled by default)."""

from .bias import Phrase, PrefixTrie, TrieLogitsProcessor

__all__ = ["Phrase", "PrefixTrie", "TrieLogitsProcessor"]
