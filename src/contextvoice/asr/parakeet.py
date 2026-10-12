"""Parakeet TDT v3 through onnx-asr's public timestamped result adapter."""

from __future__ import annotations

import math
import re
import time
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np

from contextvoice.config import MODELS_DIR
from contextvoice.types import SAMPLE_RATE, ContextBundle, Transcript, WordHyp

from ._common import LazyEngine, duration, validated_audio


def timestamped_words(result, audio_duration: float, offset: float = 0.0) -> list[WordHyp]:
    """Aggregate token logprobs geometrically. Word ends are inferred bounds.

    onnx-asr exposes token onset timestamps, not word offsets. An end is the next
    word's onset (last end = clip duration), so silence may be included. Missing
    timestamps produce no words; missing logprobs use the shared contract's 1.0.
    """
    tokens = getattr(result, "tokens", None)
    timestamps = getattr(result, "timestamps", None)
    logprobs = getattr(result, "logprobs", None)
    if tokens is None or timestamps is None:
        return []
    if len(tokens) != len(timestamps) or (logprobs is not None and len(logprobs) != len(tokens)):
        raise ValueError("onnx-asr returned inconsistent token metadata lengths")
    groups = []
    pieces, scores, onset = [], [], 0.0

    def flush():
        if pieces:
            groups.append(("".join(pieces), onset, list(scores)))
            pieces.clear()
            scores.clear()

    previous_stamp = 0.0
    for i, (token, stamp) in enumerate(zip(tokens, timestamps, strict=True)):
        stamp = float(stamp)
        if not math.isfinite(stamp) or stamp < previous_stamp or stamp < 0:
            raise ValueError("onnx-asr returned invalid/nonmonotonic token timestamps")
        previous_stamp = stamp
        stamp = min(stamp, audio_duration)
        for part in re.findall(r"\s+|\S+", token.replace("\u2581", " ")):
            if part.isspace():
                flush()
            else:
                if not pieces:
                    onset = stamp
                pieces.append(part)
                if logprobs is not None:
                    score = float(logprobs[i])
                    if math.isnan(score) or score > 0:
                        raise ValueError("onnx-asr returned invalid token logprob")
                    scores.append(score)
    flush()
    words = []
    for i, (text, stamp, scores) in enumerate(groups):
        end = groups[i + 1][1] if i + 1 < len(groups) else audio_duration
        prob = math.exp(sum(scores) / len(scores)) if scores else 1.0
        words.append(WordHyp(text=text, start=offset + stamp, end=offset + end, prob=prob))
    return words


class ParakeetEngine(LazyEngine):
    """Lazy TDT 0.6B v3; accepts context but cannot bias this backend with it."""

    name = "parakeet"
    supports_context = False
    supports_nbest = False

    def __init__(
        self,
        model: str = "nemo-parakeet-tdt-0.6b-v3",
        *,
        device: str = "cuda",
        quantization: str | None = None,
        model_dir: str | Path | None = None,
        chunk_seconds: float = 20.0,
        lock_timeout: float = -1,
        backend_factory: Callable | None = None,
        cpu_threads: int | None = None,
    ):
        super().__init__(device, lock_timeout)
        if cpu_threads is not None and cpu_threads < 1:
            raise ValueError("cpu_threads must be positive")
        self.cpu_threads = cpu_threads
        if not math.isfinite(chunk_seconds) or not 0 < chunk_seconds <= 30:
            raise ValueError("chunk_seconds must be in (0, 30]")
        self.model = model
        self.quantization = quantization
        self.model_dir = Path(model_dir) if model_dir is not None else MODELS_DIR / "parakeet"
        self.chunk_seconds = chunk_seconds
        self._backend_factory = backend_factory
        self._warned_context = False

    def _detect_device(self) -> str:
        if self._backend_factory is not None:
            return "cpu"
        import onnxruntime as ort

        if "CUDAExecutionProvider" not in ort.get_available_providers():
            return "cpu"
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load_backend(self):
        factory = self._backend_factory
        options = {}
        if factory is None:
            import onnxruntime as ort

            if self.cpu_threads is not None:
                session_options = ort.SessionOptions()
                session_options.intra_op_num_threads = self.cpu_threads
                session_options.inter_op_num_threads = 1
                options["sess_options"] = session_options

            if self.effective_device == "cuda":
                import torch  # noqa: F401

                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
            if (
                self.effective_device == "cuda"
                and "CUDAExecutionProvider" not in ort.get_available_providers()
            ):
                raise RuntimeError(
                    "Parakeet CUDA requires onnxruntime-gpu; use device='cpu' explicitly"
                )
            import onnx_asr

            factory = onnx_asr.load_model
        providers = {
            "cpu": ["CPUExecutionProvider"],
            "cuda": [
                (
                    "CUDAExecutionProvider",
                    {
                        "cudnn_conv_use_max_workspace": "0",
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "arena_extend_strategy": "kSameAsRequested",
                    },
                ),
                "CPUExecutionProvider",
            ],
        }[self.effective_device]
        # Do not create model_dir first: onnx-asr treats an existing path as an
        # offline model directory. A missing path is downloaded on first load.
        backend = factory(
            self.model,
            path=str(self.model_dir),
            quantization=self.quantization,
            providers=providers,
            **options,
        )
        if not hasattr(backend, "with_timestamps"):
            warnings.warn("onnx-asr backend has no timestamps; returning text only", RuntimeWarning)
            return backend
        return backend.with_timestamps()

    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript:
        a = validated_audio(audio)
        if not a.size:
            return self._empty()
        if (
            ctx is not None
            and (ctx.terms or ctx.summary or ctx.snippets)
            and not self._warned_context
        ):
            warnings.warn(
                "Parakeet onnx-asr has no context/hotword API; ctx is ignored", RuntimeWarning
            )
            self._warned_context = True
        with self._call() as start:
            try:
                return self._transcribe(a, start)
            except BaseException as error:
                self._clear_failed_backend_frames(error)
                raise

    def _transcribe(self, a, start):
        self._ensure_backend()
        texts, words = [], []
        chunk_size = max(1, int(self.chunk_seconds * SAMPLE_RATE))
        for first in range(0, len(a), chunk_size):
            chunk = a[first : first + chunk_size]
            result = self._backend.recognize(chunk, sample_rate=SAMPLE_RATE)
            try:
                texts.append((result if isinstance(result, str) else result.text).strip())
                if not isinstance(result, str):
                    words.extend(timestamped_words(result, duration(chunk), first / SAMPLE_RATE))
            finally:
                result = None
        return Transcript(
            text=" ".join(t for t in texts if t),
            words=words,
            engine=self.name,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
