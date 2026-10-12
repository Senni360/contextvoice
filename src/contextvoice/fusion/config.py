"""Conservative, independently tunable fusion policy (no model downloads)."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FusionConfig:
    max_span_words: int = 6
    max_word_count_delta: int = 1
    max_terms: int = 256
    min_term_weight: float = 0.25
    max_asr_confidence: float = 0.65
    min_phone_confidence: float = 0.55
    min_phone_coverage: float = 0.50
    min_phones: int = 2
    max_phone_distance: float = 0.20
    min_lexical_similarity: float = 0.45
    min_word_count_similarity: float = 0.75
    min_acoustic_gain: float = 0.04
    min_candidate_score: float = 0.72
    min_replace_score: float = 0.82
    ambiguity_margin: float = 0.06
    max_alternatives: int = 3
    exact_mappings: bool = True
    mode: str = "conservative"
    ambiguous_spoken_forms: tuple[str, ...] = ("use state", "click house")

    def __post_init__(self) -> None:
        if self.mode not in ("conservative", "identifier_dictation"):
            raise ValueError("mode must be conservative or identifier_dictation")
        if not isinstance(self.ambiguous_spoken_forms, tuple) or any(
            not isinstance(form, str) or not form.strip() for form in self.ambiguous_spoken_forms
        ):
            raise ValueError("ambiguous_spoken_forms must be a tuple of nonempty strings")
        for name in ("max_span_words", "max_terms", "min_phones", "max_alternatives"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.max_word_count_delta, int) or self.max_word_count_delta < 0:
            raise ValueError("max_word_count_delta must be a nonnegative integer")
        if not math.isfinite(self.min_term_weight) or self.min_term_weight < 0:
            raise ValueError("min_term_weight must be finite and nonnegative")
        for name in (
            "max_asr_confidence",
            "min_phone_confidence",
            "min_phone_coverage",
            "max_phone_distance",
            "min_lexical_similarity",
            "min_word_count_similarity",
            "min_acoustic_gain",
            "min_candidate_score",
            "min_replace_score",
            "ambiguity_margin",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be finite and in [0, 1]")
        if self.min_replace_score < self.min_candidate_score:
            raise ValueError("min_replace_score must be >= min_candidate_score")
