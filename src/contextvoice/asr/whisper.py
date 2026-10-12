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
    terms = []
    for text in dict.fromkeys(t.text.strip() for t in ctx.top_terms(max_terms) if t.text.strip()):
        if len(", ".join([*terms, text])) <= 1500:
            terms.append(text)
    hotwords = ", ".join(terms) or None
    summary = " ".join(ctx.summary.split())[:500]
    summary = summary[: min(500, 1999 - len(hotwords or ""))]
    prompt = " ".join(x for x in [summary, hotwords] if x) or None
    return prompt, hotwords


def budgeted_context_hints(ctx, max_terms, tokenizer):
    """Keep complete weighted terms within the combined decoder hint budget.

    Small hints retain their public API strings. Large hints use the summary
    alone as initial_prompt, avoiding duplication of the hotwords. Reserve
    eight prefix positions and 248 speech positions in the 448-token decoder.
    """
    configured = (
        list(dict.fromkeys(t.text.strip() for t in ctx.top_terms(max_terms) if t.text.strip()))
        if ctx is not None
        else []
    )
    prompt, hotwords = context_hints(ctx, max_terms)

    def count(value):
        return (
            len(tokenizer.encode(" " + value.strip(), add_special_tokens=False).ids) if value else 0
        )

    if tokenizer is not None and count(prompt) + count(hotwords) > 192:
        summary_words = []
        for word in ctx.summary.split():
            candidate = " ".join([*summary_words, word])
            if len(candidate) > 500 or count(candidate) > 48:
                break
            summary_words.append(word)
        prompt = " ".join(summary_words) or None
        selected = []
        for term in configured:
            candidate = ", ".join([*selected, term])
            if len(candidate) <= 1500 and count(prompt) + count(candidate) <= 192:
                selected.append(term)
        hotwords = ", ".join(selected) or None
    else:
        selected = []
        for term in configured:
            candidate = ", ".join([*selected, term])
            if len(candidate) <= 1500:
                selected.append(term)
    # Independently cap hotwords below faster-whisper's own 223-token truncation,
    # so it cannot split a complete identifier selected by our combined budget.
    diagnostics = {
        "configured_max_terms": max_terms,
        "configured_terms": configured,
        "effective_terms": selected,
        "configured_count": len(configured),
        "effective_count": len(selected),
        "initial_prompt": prompt,
        "hotwords": hotwords,
        "initial_prompt_tokens": count(prompt) if tokenizer is not None else None,
        "hotword_tokens": count(hotwords) if tokenizer is not None else None,
        "combined_hint_tokens": count(prompt) + count(hotwords) if tokenizer is not None else None,
        "hint_budget_tokens": 192,
        "prefix_reserved_tokens": 8,
        "decode_reserved_tokens": 248,
        "decoder_positions": 448,
    }
    return prompt, hotwords, diagnostics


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
        cpu_threads: int = 2,
    ):
        super().__init__(device, lock_timeout)
        if beam_size < 1 or max_context_terms < 0:
            raise ValueError("beam_size must be positive and max_context_terms nonnegative")
        if cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        self.model = model
        self.compute_type = compute_type
        self.language = language
        self.beam_size = beam_size
        self.vad_filter = vad_filter
        self.model_dir = Path(model_dir) if model_dir is not None else MODELS_DIR / "whisper"
        self.local_files_only = local_files_only
        self.max_context_terms = max_context_terms
        self._backend_factory = backend_factory
        self.cpu_threads = cpu_threads
        self.hint_diagnostics = {}

    def _detect_device(self) -> str:
        if self._backend_factory is not None:
            return "cpu"
        import ctranslate2

        if not ctranslate2.get_cuda_device_count():
            return "cpu"
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_backend(self):
        model = self.model
        prefetched = self.model_dir / "large-v3-turbo"
        if model in {"large-v3-turbo", "turbo"} and (prefetched / "model.bin").is_file():
            model = str(prefetched)
        factory = self._backend_factory
        if factory is None:
            # On Windows, importing torch loads its bundled CUDA/cuDNN DLLs.
            if self.effective_device == "cuda":
                import torch  # noqa: F401
            from faster_whisper import WhisperModel

            factory = WhisperModel
        return factory(
            model,
            device=self.effective_device,
            compute_type=self.compute_type
            or ("int8" if self.effective_device == "cpu" else "float16"),
            download_root=str(self.model_dir),
            local_files_only=self.local_files_only,
            cpu_threads=self.cpu_threads,
        )

    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript:
        a = validated_audio(audio)
        if not a.size:
            return self._empty()
        with self._call() as start:
            # The helper unwinds before _call clears failed traceback frames.
            # An executing transcribe frame cannot be cleared and can retain
            # backend references on the interpreter's evaluation stack.
            try:
                return self._transcribe(a, ctx, start)
            except BaseException as error:
                # Clear before contextlib.__exit__ copies the traceback into
                # an active frame while throwing it into the guard generator.
                self._clear_failed_backend_frames(error)
                raise

    def _transcribe(self, a, ctx, start):
        self._ensure_backend()
        prompt, hotwords, self.hint_diagnostics = budgeted_context_hints(
            ctx, self.max_context_terms, getattr(self._backend, "hf_tokenizer", None)
        )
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
        segment = word = None
        try:
            for segment in segments:
                text_parts.append(segment.text.strip())
                for word in segment.words or []:
                    if word.word.strip():
                        probability = float(word.probability)
                        if not np.isfinite(probability) or not 0 <= probability <= 1:
                            raise ValueError(
                                "Whisper word probability must be finite and between 0 and 1"
                            )
                        words.append(
                            WordHyp(
                                text=word.word.strip(),
                                start=float(word.start),
                                end=float(word.end),
                                prob=probability,
                            )
                        )
        finally:
            try:
                close = getattr(segments, "close", None)
                if close is not None:
                    close()
            finally:
                # Current transcribe frame cannot be cleared by traceback.clear_frames.
                # Drop every result/iterator reference before _call releases the lock.
                segments = segment = word = _info = close = None
        return Transcript(
            text=" ".join(p for p in text_parts if p),
            words=words,
            engine=self.name,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
