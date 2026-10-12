"""Optional CPU-only FP32 wav2vec2 ONNX adapter; never imports torch."""

from __future__ import annotations

import gc
import json
import threading
import time
from pathlib import Path

import numpy as np

from contextvoice.types import SAMPLE_RATE, PhoneSeq

from .engine import decode_ctc


class OnnxPhonemeEngine:
    """Local FP32 export of the base model, using CPUExecutionProvider only.

    Frame-run decoding and per-chunk normalization match the torch adapter.
    Real-speech parity must be checked before interpreting runtime/export
    differences as acoustic quality differences. Construction loads nothing.
    """

    name = "wav2vec2-espeak-onnx-fp32"

    def __init__(self, model_dir: str | Path, *, threads: int = 4, chunk_seconds: float = 20):
        if not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        if not np.isfinite(chunk_seconds) or chunk_seconds < 0.1:
            raise ValueError("chunk_seconds must be finite and at least 0.1")
        self.model_id = str(model_dir)
        self.model_dir = Path(model_dir)
        self.threads = threads
        self.chunk_seconds = chunk_seconds
        self._session = None
        self._vocab = None
        self._lock = threading.RLock()

    def _load(self):
        if self._session is not None:
            return
        import onnxruntime as ort

        vocab = json.loads((self.model_dir / "vocab.json").read_text(encoding="utf-8"))
        if vocab["sample_rate"] != SAMPLE_RATE:
            raise ValueError("ONNX export must use 16000 Hz")
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            str(self.model_dir / "model.fp32.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._session, self._vocab = session, vocab

    def recognize(self, audio: np.ndarray) -> PhoneSeq:
        audio = np.asarray(audio)
        if audio.ndim != 1 or audio.dtype != np.float32 or not np.isfinite(audio).all():
            raise ValueError("audio must be finite mono float32 at 16000 Hz")
        begun = time.perf_counter()
        result = PhoneSeq(engine=self.name)
        if len(audio) >= 400:
            with self._lock:
                self._load()
                vocab = {int(k): v for k, v in self._vocab["id_to_phoneme"].items()}
                chunk_size = int(self.chunk_seconds * SAMPLE_RATE)
                for offset in range(0, len(audio), chunk_size):
                    chunk = audio[offset : offset + chunk_size]
                    if len(chunk) < 400:
                        continue
                    normalized = ((chunk - chunk.mean()) / np.sqrt(chunk.var() + 1e-7)).astype(
                        np.float32
                    )
                    logits = self._session.run(None, {"input_values": normalized[None, :]})[0][0]
                    seq = decode_ctc(
                        logits,
                        vocab,
                        blank_id=int(self._vocab["blank_id"]),
                        frame_stride=320 / SAMPLE_RATE,
                        duration=len(chunk) / SAMPLE_RATE,
                        engine=self.name,
                    )
                    for phone in seq.phones:
                        phone.start += offset / SAMPLE_RATE
                        phone.end += offset / SAMPLE_RATE
                    result.phones.extend(seq.phones)
        result.latency_ms = (time.perf_counter() - begun) * 1000
        return result

    def close(self):
        with self._lock:
            self._session = self._vocab = None
            gc.collect()
