"""Conservative context fusion, with explicit no-phone ablation."""

from .config import FusionConfig
from .matcher import fuse, fuse_no_phones
from .result import FusedTranscript

__all__ = ["FusedTranscript", "FusionConfig", "fuse", "fuse_no_phones"]
