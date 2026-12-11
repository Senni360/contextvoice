"""Lazy wav2vec2 eSpeak-IPA CTC recognizer with frame-run phone timings."""

from __future__ import annotations

import gc
import threading
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from contextvoice.types import SAMPLE_RATE, Phone, PhoneSeq

DEFAULT_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


def decode_ctc(
    logits: np.ndarray,
    id_to_phone: dict[int, str],
    *,
    blank_id: int,
    frame_stride: float,
    duration: float,
    engine: str = "wav2vec2-espeak",
    special_ids: set[int] | None = None,
) -> PhoneSeq:
    """Collapse repeated CTC IDs; a blank separates two copies of a phone.

    Timings cover nonblank frame runs (not forced alignment). Phone confidence
    is the mean posterior of the emitted ID across that run. Multi-character
    model tokens are kept intact; phone_distance/search normalize them later.
    """
    scores = np.asarray(logits)
    if scores.ndim != 2 or scores.shape[1] == 0:
        raise ValueError("logits must have shape [frames, vocabulary]")
    if not np.isfinite(scores).all():
        raise ValueError("logits must be finite")
    if (
        not np.isfinite(frame_stride)
        or not np.isfinite(duration)
        or frame_stride <= 0
        or duration < 0
    ):
        raise ValueError(
            "frame_stride must be finite and positive; duration finite and nonnegative"
        )
    if not 0 <= blank_id < scores.shape[1]:
        raise ValueError("blank_id must index the vocabulary")
    if not len(scores):
        return PhoneSeq(engine=engine)
    ids = scores.argmax(axis=-1)
    shifted = scores - scores.max(axis=-1, keepdims=True)
    posterior = np.exp(shifted)
    posterior /= posterior.sum(axis=-1, keepdims=True)
    skip = {blank_id, *(special_ids or set())}
    phones: list[Phone] = []
    i = 0
    while i < len(ids):
        token = int(ids[i])
        j = i + 1
        while j < len(ids) and ids[j] == token:
            j += 1
        symbol = id_to_phone.get(token, "")
        if token not in skip and symbol.strip() and symbol != "|" and not symbol.startswith("<"):
            start = min(i * frame_stride, duration)
            end = min(j * frame_stride, duration)
            if end > start:
                phones.append(Phone(symbol, start, end, float(posterior[i:j, token].mean())))
        i = j
    return PhoneSeq(phones=phones, engine=engine)


class PhonemeEngine:
    """Recognize mono float32 16 kHz audio using an optional local HF checkpoint.

    Constructing this object downloads/loads nothing. CPU weights are cached;
    CUDA transfer and inference always hold util.gpu_lock, and weights return
    to CPU before releasing it. Default 20 s chunks cap activation memory.
    Chunk boundaries are approximate and have no overlap/forced alignment.
    """

    name = "wav2vec2-espeak"

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        device: str = "auto",
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        chunk_seconds: float = 20.0,
        gpu_timeout: float = 120.0,
    ):
        if not np.isfinite(chunk_seconds) or chunk_seconds < 0.1:
            raise ValueError("chunk_seconds must be at least 0.1")
        self.model_id = model_id
        self.device = device
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.chunk_seconds = chunk_seconds
        self.gpu_timeout = gpu_timeout
        self._model = None
        self._extractor = None
        self._tokenizer = None
        self._lock = threading.RLock()

    def _load(self):
        if self._model is not None:
            return
        # Import config before transformers/HF so downloads always live under the data root.
        from contextvoice.config import MODELS_DIR

        try:
            from transformers import (
                Wav2Vec2FeatureExtractor,
                Wav2Vec2ForCTC,
                Wav2Vec2PhonemeCTCTokenizer,
            )
        except ImportError as exc:
            raise RuntimeError("PhonemeEngine requires torch and transformers") from exc
        kwargs = {
            "cache_dir": str(self.cache_dir or MODELS_DIR / "phonetics"),
            "local_files_only": self.local_files_only,
        }
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_id, **kwargs)
        # No text phonemization is needed for acoustic decoding. Disable tokenizer
        # G2P, which otherwise requires a separately installed eSpeak binary.
        tokenizer = Wav2Vec2PhonemeCTCTokenizer.from_pretrained(
            self.model_id,
            do_phonemize=False,
            **kwargs,
        )
        model = Wav2Vec2ForCTC.from_pretrained(self.model_id, **kwargs).eval()
        self._extractor, self._tokenizer, self._model = extractor, tokenizer, model

    def recognize(self, audio: np.ndarray) -> PhoneSeq:
        audio = np.asarray(audio)
        if audio.ndim != 1 or audio.dtype != np.float32:
            raise ValueError("audio must be mono float32 at 16000 Hz; use types.as_mono16k")
        if not np.isfinite(audio).all():
            raise ValueError("audio must be finite")
        begun = time.perf_counter()
        result = PhoneSeq(engine=self.name)
        # wav2vec2's convolutional receptive field is 400 samples for this model.
        if len(audio) < 400:
            result.latency_ms = (time.perf_counter() - begun) * 1000
            return result
        with self._lock:
            self._load()
            import torch

            from contextvoice import util

            device = self.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            is_cuda = torch.device(device).type == "cuda"
            guard = util.gpu_lock(timeout=self.gpu_timeout) if is_cuda else nullcontext()
            with guard:
                try:
                    result = self._recognize(audio, device, torch)
                except BaseException as error:
                    # The helper has unwound, so its locals and backend frames
                    # can be cleared before model offload/cache cleanup/unlock.
                    self._clear_failed_tensor_frames(error)
                    raise
                finally:
                    if is_cuda:
                        self._model.to("cpu")
                        # PyTorch retains cuBLAS workspaces independently of model
                        # tensors; empty_cache alone cannot release these allocations.
                        clear_workspaces = getattr(
                            getattr(torch, "_C", None), "_cuda_clearCublasWorkspaces", None
                        )
                        if clear_workspaces is not None:
                            clear_workspaces()
                        gc.collect()
                        torch.cuda.empty_cache()
        result.latency_ms = (time.perf_counter() - begun) * 1000
        return result

    def _recognize(self, audio, device, torch):
        result = PhoneSeq(engine=self.name)
        self._model.to(device)
        stride = np.prod(self._model.config.conv_stride) / SAMPLE_RATE
        vocab = {v: k for k, v in self._tokenizer.get_vocab().items()}
        chunk_size = int(self.chunk_seconds * SAMPLE_RATE)
        with torch.inference_mode():
            for offset in range(0, len(audio), chunk_size):
                chunk = audio[offset : offset + chunk_size]
                if len(chunk) < 400:
                    continue
                inputs = self._extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt")
                inputs = {k: v.to(device) for k, v in inputs.items()}
                output = self._model(**inputs)
                logits = output.logits[0].float().cpu().numpy()
                seq = decode_ctc(
                    logits,
                    vocab,
                    blank_id=self._model.config.pad_token_id,
                    frame_stride=float(stride),
                    duration=len(chunk) / SAMPLE_RATE,
                    engine=self.name,
                    special_ids=set(self._tokenizer.all_special_ids),
                )
                for phone in seq.phones:
                    phone.start += offset / SAMPLE_RATE
                    phone.end += offset / SAMPLE_RATE
                result.phones.extend(seq.phones)
                del inputs, output, logits
        return result

    @staticmethod
    def _clear_failed_tensor_frames(error):
        pending, seen = [error], set()
        while pending:
            failure = pending.pop()
            if id(failure) in seen:
                continue
            seen.add(id(failure))
            if failure.__traceback__ is not None:
                stack = "".join(traceback.format_tb(failure.__traceback__))
                failure.add_note("Phonetics stack before releasing tensor references:\n" + stack)
                traceback.clear_frames(failure.__traceback__)
                # Generator closure cells can survive clear_frames on Python 3.12.
                # Keep stack locations in the note without retaining those frames.
                failure.__traceback__ = None
            for chained in (failure.__cause__, failure.__context__):
                if chained is not None:
                    pending.append(chained)

    def close(self):
        """Release retained CPU model weights. Safe to load again on the next call."""
        with self._lock:
            self._model = self._extractor = self._tokenizer = None
            gc.collect()


Wav2Vec2PhonemeEngine = PhonemeEngine
