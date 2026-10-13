"""Opt-in experimental Whisper teacher forcing; never imported by the product pipeline."""

from .scorer import ForcedWhisperScorer, pair_evidence

__all__ = ["ForcedWhisperScorer", "pair_evidence"]
