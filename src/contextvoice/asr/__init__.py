"""Local ASR engines; model backends are imported only on first use."""

from .parakeet import ParakeetEngine
from .whisper import WhisperEngine

__all__ = ["WhisperEngine", "ParakeetEngine"]
