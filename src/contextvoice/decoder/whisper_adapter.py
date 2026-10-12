"""Executable PyTorch Whisper adapter where CTranslate2 exposes no logit hook.

Uses DecodingTask's internal logit_filters and a capturing sequence ranker, never
global monkey patches. API compatibility is checked when constructing each task.
Single audio chunks <=30 seconds; whole-file segmentation remains ASR-owned.
"""

from __future__ import annotations

import time

from contextvoice.types import ContextBundle, Transcript

from .bias import PrefixTrieBias, TokenBiasFilter


class _CaptureRanker:
    def __init__(self, task):
        self.task = task
        self.original = task.sequence_ranker
        self.hypotheses: list[tuple[str, float]] = []

    def rank(self, tokens, sum_logprobs):
        if len(tokens) != 1:
            raise ValueError("adapter accepts exactly one audio chunk")
        values = {}
        for ids, score in zip(tokens[0], sum_logprobs[0]):
            text = self.task.tokenizer.decode(ids.tolist()).strip()
            length = len(ids)
            penalty = (
                length
                if self.task.options.length_penalty is None
                else ((5 + length) / 6) ** self.task.options.length_penalty
            )
            normalized = float(score) / max(penalty, 1)
            values[text] = max(normalized, values.get(text, -float("inf")))
        self.hypotheses = sorted(values.items(), key=lambda item: item[1], reverse=True)
        return self.original.rank(tokens, sum_logprobs)


def configure_task(
    task, ctx: ContextBundle | None, *, strength: float = 2.0, max_terms: int = 96
) -> _CaptureRanker:
    """Attach trie and n-best capture to an already-created Whisper DecodingTask.

    This is CPU-testable with a fake task and performs no model loading or calls.
    """
    required = ("tokenizer", "sample_begin", "logit_filters", "sequence_ranker", "options")
    if any(not hasattr(task, name) for name in required):
        raise RuntimeError("unsupported OpenAI Whisper DecodingTask API")
    if ctx and ctx.terms and strength:
        trie = PrefixTrieBias.from_context(
            ctx, task.tokenizer, strength=strength, max_terms=max_terms
        )
        hook = TokenBiasFilter(
            trie, sample_begin=task.sample_begin, text_token_limit=task.tokenizer.eot
        )
        # Timestamp rules aggregate text probabilities, so contextual changes must
        # occur before that aggregation, while preserving suppression masks.
        index = next(
            (
                i
                for i, f in enumerate(task.logit_filters)
                if type(f).__name__ == "ApplyTimestampRules"
            ),
            len(task.logit_filters),
        )
        task.logit_filters.insert(index, hook)
    ranker = _CaptureRanker(task)
    task.sequence_ranker = ranker
    return ranker


class WhisperLogitsAdapter:
    """Lazy OpenAI Whisper chunk engine; all GPU model use holds util.gpu_lock.

    Optional dependency: openai-whisper. Model weights and tokenizer cache on D:.
    Default CPU/tiny.en makes an executable low-resource reference implementation.
    """

    name = "whisper-trie"

    def __init__(
        self,
        model_name: str = "tiny.en",
        *,
        device: str = "cpu",
        beam_size: int = 5,
        strength: float = 2.0,
        model=None,
    ):
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if not 1 <= beam_size <= 16 or not 0 <= strength <= 10:
            raise ValueError("invalid beam/strength")
        self.model_name, self.device = model_name, device
        self.beam_size, self.strength, self._model = beam_size, strength, model

    def transcribe(self, audio, ctx: ContextBundle | None = None) -> Transcript:
        import contextlib
        import os

        from contextvoice.config import DATA_ROOT, MODELS_DIR
        from contextvoice.util import gpu_lock

        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(DATA_ROOT / "tokenizer_cache"))
        import numpy as np
        import whisper
        from whisper.decoding import DecodingOptions, DecodingTask

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not 0 < len(audio) <= 30 * 16000 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono float32 16 kHz audio, (0,30] seconds")
        start = time.perf_counter()
        lock = gpu_lock(timeout=60) if self.device == "cuda" else contextlib.nullcontext()
        with lock:
            if self._model is None:
                self._model = whisper.load_model(
                    self.model_name, device=self.device, download_root=str(MODELS_DIR / "whisper")
                )
            task = DecodingTask(
                self._model,
                DecodingOptions(
                    language="en",
                    task="transcribe",
                    beam_size=self.beam_size,
                    without_timestamps=True,
                    fp16=self.device == "cuda",
                ),
            )
            ranker = configure_task(task, ctx, strength=self.strength)
            mel = whisper.log_mel_spectrogram(
                whisper.pad_or_trim(audio), n_mels=self._model.dims.n_mels
            ).to(self.device)
            decoded = task.run(mel.unsqueeze(0))[0]
        return Transcript(
            text=decoded.text.strip(),
            nbest=ranker.hypotheses,
            engine=self.name,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    def close(self) -> None:
        """Release model VRAM; use when switching components on the shared GPU."""
        if self._model is not None:
            if self.device == "cuda":
                from contextvoice.util import gpu_lock

                with gpu_lock(timeout=60):
                    self._model = None
                    import torch

                    torch.cuda.empty_cache()
            else:
                self._model = None
