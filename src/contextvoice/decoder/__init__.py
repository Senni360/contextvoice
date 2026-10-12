"""Experimental, candidate-constrained ContextVoice decoding.

Heavy model libraries and the network client are loaded only when used.
"""

from .rescore import NBestRescorer, RescoreResult
from .spans import ConstrainedSpanDecoder, SpanDecodeResult, build_uncertain_spans
from .bias import PrefixTrieBias, TokenBiasFilter

__all__ = [
    "NBestRescorer", "RescoreResult", "ConstrainedSpanDecoder", "SpanDecodeResult",
    "build_uncertain_spans", "PrefixTrieBias", "TokenBiasFilter",
]
