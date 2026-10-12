"""True CTranslate2 beam n-best bridge for short Whisper chunks.

faster-whisper's public transcribe generator yields only the winning sequence.
This adapter calls its underlying CTranslate2 generate(num_hypotheses=N) rather
than labelling prompt variants or repeated greedy runs as a beam n-best list.
It does not claim to support logits callbacks or shallow fusion.
"""

from __future__ import annotations

import contextlib
import math
import time

from contextvoice.types import ContextBundle, Transcript, WordHyp


class CTranslate2NBestAdapter:
    name = "faster-whisper-nbest"

    def __init__(
        self,
        model_name: str = "tiny.en",
        *,
        device: str = "cpu",
        beam_size: int = 5,
        num_hypotheses: int = 5,
        use_hints: bool = False,
        word_timestamps: bool = True,
        cpu_threads: int = 2,
        model=None,
        tokenizer=None,
    ):
        if device not in ("cpu", "cuda") or not 1 <= num_hypotheses <= beam_size <= 16:
            raise ValueError("invalid device or beam/nbest size")
        self.model_name, self.device = model_name, device
        self.beam_size, self.num_hypotheses = beam_size, num_hypotheses
        self.use_hints, self.word_timestamps = use_hints, word_timestamps
        if type(cpu_threads) is not int or not 1 <= cpu_threads <= 2:
            raise ValueError("cpu_threads must be 1 or 2")
        self.cpu_threads = cpu_threads
        self._model, self._tokenizer = model, tokenizer

    def transcribe(self, audio, ctx: ContextBundle | None = None) -> Transcript:
        import numpy as np

        from contextvoice.config import MODELS_DIR
        from contextvoice.util import gpu_lock

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or not 0 < len(audio) <= 30 * 16000 or not np.isfinite(audio).all():
            raise ValueError("expected finite mono 16 kHz audio, (0,30] seconds")
        start = time.perf_counter()
        lock = gpu_lock(timeout=60) if self.device == "cuda" else contextlib.nullcontext()
        with lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type="int8" if self.device == "cpu" else "float16",
                    cpu_threads=self.cpu_threads,
                    download_root=str(MODELS_DIR / "faster-whisper"),
                )
            model = self._model
            if self._tokenizer is None:
                from faster_whisper.tokenizer import Tokenizer

                self._tokenizer = Tokenizer(
                    model.hf_tokenizer,
                    model.model.is_multilingual,
                    task="transcribe",
                    language="en",
                )
            tokenizer = self._tokenizer
            features = model.feature_extractor(audio)
            num_frames = min(features.shape[-1], model.feature_extractor.nb_max_frames)
            features = features[:, : model.feature_extractor.nb_max_frames]
            features = np.pad(
                features, ((0, 0), (0, model.feature_extractor.nb_max_frames - num_frames))
            )
            encoded = model.encode(features)
            hotwords = (
                " ".join(t.text for t in ctx.top_terms(48)) if self.use_hints and ctx else None
            )
            prompt = model.get_prompt(tokenizer, [], without_timestamps=True, hotwords=hotwords)
            controls = [
                getattr(tokenizer, name, None)
                for name in ("transcribe", "translate", "sot", "sot_prev", "sot_lm", "no_speech")
            ]
            suppress = sorted(
                set(list(tokenizer.non_speech_tokens) + [t for t in controls if isinstance(t, int)])
            )
            output = model.model.generate(
                encoded,
                [prompt],
                beam_size=self.beam_size,
                num_hypotheses=self.num_hypotheses,
                length_penalty=1,
                return_scores=True,
                return_no_speech_prob=True,
                max_length=448,
                suppress_blank=True,
                suppress_tokens=suppress,
                sampling_temperature=0.0,
            )[0]
            pairs = list(zip(output.sequences_ids, output.scores, strict=True))
            if not pairs or any(not math.isfinite(float(score)) for _, score in pairs):
                raise ValueError("backend returned invalid hypotheses")
            best_tokens, best_score = pairs[0]
            avg_logprob = best_score * len(best_tokens) / (len(best_tokens) + 1)
            if output.no_speech_prob > 0.6 and avg_logprob < -1:
                return Transcript(
                    "", engine=self.name, latency_ms=(time.perf_counter() - start) * 1000
                )
            hypotheses = {}
            for tokens, score in pairs:
                text = tokenizer.decode(tokens).strip()
                hypotheses[text] = max(float(score), hypotheses.get(text, -math.inf))
            nbest = sorted(hypotheses.items(), key=lambda pair: pair[1], reverse=True)
            words = []
            if self.word_timestamps:
                alignment = model.find_alignment(
                    tokenizer, [list(best_tokens)], encoded, num_frames
                )[0]
                words = [
                    WordHyp(
                        w["word"].strip(),
                        max(0, w["start"]),
                        min(len(audio) / 16000, w["end"]),
                        w["probability"],
                    )
                    for w in alignment
                    if w["word"].strip()
                ]
        return Transcript(
            nbest[0][0],
            words=words,
            engine=self.name,
            nbest=nbest,
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    def close(self):
        if self._model is not None:
            from contextvoice.util import gpu_lock

            lock = gpu_lock(timeout=60) if self.device == "cuda" else contextlib.nullcontext()
            with lock:
                self._model.model.unload_model()
                self._model = self._tokenizer = None
