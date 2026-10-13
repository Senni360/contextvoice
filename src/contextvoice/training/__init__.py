"""CPU decision training and dependency-light JSON inference."""

from .features import FEATURE_NAMES, FEATURE_VERSION, extract_features
from .model import DecisionModel

__all__ = ["FEATURE_NAMES", "FEATURE_VERSION", "DecisionModel", "extract_features"]
