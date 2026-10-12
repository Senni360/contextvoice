"""faster-whisper's public transcription API, without invented beam alternatives."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from contextvoice.config import MODELS_DIR
from contextvoice.types import ContextBundle, Transcript, WordHyp

from ._common import LazyEngine, validated_audio


def context_hints(ctx: ContextBundle | None, max_terms: int = 64) -> tuple[str | None, str | None]:
    """Bounded, weighted written terms plus summary; no imperative prompt template."""
    if ctx is None:
        return None, None
    terms = list(dict.fromkeys(t.text.strip() for t in ctx.top_terms(max_terms) if t.text.strip()))
    hotwords = ", ".join(terms)[:1500] or None
    summary = " ".join(ctx.summary.split())[:500]
    prompt = " ".join(x for x in [summary, hotwords] if x)[:2000] or None
    return prompt, hotwords


class WhisperEngine(LazyEngine):
    """Lazy large-v3-turbo. Input is mono float32 16 kHz; output is Transcript.

    ``backend_factory`` is an offline-test seam with WhisperModel's constructor
    signature. Beam search improves the selected result but does not expose
    n-best in faster-whisper; Transcript.nbest and word alternatives stay empty.
    """

    name = "whisper"
    supports_context = True
    supports_nbest = False

    def __init__(
        self,
        model: str = "large-v3-turbo",
        *,
        device: str = "cuda",
        compute_type: str | None = None,
        language: str | None = "en",
        beam_size: int = 5,
        vad_filter: bool = True,
        model_dir: str | Path | None = None,
        local_files_only: bool = False,
        max_context_terms: int = 64,
        lock_timeout: float = -1,
        backend_factory: Callable | None = None,
    ):
        super().__init__(device, lock_timeout)
        if beam_size < 1 or max_context_terms < 0:
            raise ValueError("beam_size must be positive and max_context_terms nonnegative")
        self.model = model
        self.compute_type = compute_type or ("int8" if device == "cpu" else "float16")
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.model_dir = Path(model_dir) if model_dir is not None else MODELS_DIR / "whisper"
        self.local_files_only = local_files_only
        self.max_context_terms = max_context_terms
        self._backend_factory = backend_factory

    def _load_backend(self):
        model = self.model
        prefetched = self.model_dir / "large-v3-turbo"
        if model in {"large-v3-turbo", "turbo"} and (prefetched / "model.bin").is_file():
            model = str(prefetched)
        factory = self._backend_factory
        if factory is None:
            # On Windows, importing torch loads its bundled CUDA/cuDNN DLLs.
            if self.device != "cpu":
                import torch  # noqa: F401
            from faster_whisper import WhisperModel

            factory = WhisperModel
        return factory(
            model,
            device=self.device,
            compute_type=self.compute_type,
            download_root=str(self.model_dir),
            local_files_only=self.local_files_only,
        )

    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript:
        a = validated_audio(audio)
        if not a.size:
            return self._empty()
        prompt, hotwords = context_hints(ctx, self.max_context_terms)
        with self._call() as start:
            segments, _info = self._ensure_backend().transcribe(
                a,
                language=self.language,
                beam_size=self.beam_size,
                temperature=0.0,
                initial_prompt=prompt,
                hotwords=hotwords,
                word_timestamps=True,
                vad_filter=self.vad_filter,
                condition_on_previous_text=False,
            )
            text_parts, words = [], []
            # The backend returns a generator: inference and timing finish here,
            # while the GPU lock is still held.
            for segment in segments:
                text_parts.append(segment.text.strip())
                for word in segment.words or []:
                    if word.word.strip():
                        words.append(
                            WordHyp(
                                text=word.word.strip(),
                                start=float(word.start),
                                end=float(word.end),
                                prob=float(word.probability),
                            )
                        )
            del segments
            return Transcript(
                text=" ".join(p for p in text_parts if p),
                words=words,
                engine=self.name,
                latency_ms=(time.perf_counter() - start) * 1000,
            )
