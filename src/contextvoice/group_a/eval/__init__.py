"""CPU-only Group A evidence protocol; never calls models or providers."""

from .scoring import score_outputs

__all__ = ["score_outputs"]
