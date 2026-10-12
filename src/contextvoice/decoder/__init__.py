"""Experimental, candidate-constrained ContextVoice decoding.

Heavy model libraries and the network client are loaded only when used.
"""

from .api import decode, rescore
from .bias import PrefixTrieBias, TokenBiasFilter
from .rescore import NBestRescorer, RescoreResult
from .spans import ConstrainedSpanDecoder, SpanDecodeResult, build_uncertain_spans

__all__ = [
    "ConstrainedSpanDecoder",
    "NBestRescorer",
    "PrefixTrieBias",
    "RescoreResult",
    "SpanDecodeResult",
    "TokenBiasFilter",
    "build_uncertain_spans",
    "decode",
    "rescore",
]
