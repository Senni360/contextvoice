"""Score P(text | audio), NOT P(audio | text), with CTranslate2 teacher forcing.

align() normalizes over text vocabulary and omits EOT. Its scores contain a
language prior and are not calibrated acoustic probabilities. Silence subtraction
is an experimental prior-cancellation ablation, not a likelihood-ratio guarantee.
Use only inside an externally guarded WhisperEngine.session(), releasing encoded
audio before releasing the session. This class neither loads nor retains a model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from time import perf_counter

import numpy as np


def pair_evidence(base: dict, alternative: dict, *, following_tokens: int = 3) -> dict:
    """Compare identical token prefixes, including a bounded common continuation.

    Full-sequence deltas are kept as an ablation. Local sums avoid diluting an
    edited span by utterance length; mean deltas measure tokenization sensitivity.
    No reference text, target labels, or context enters this operation.
    """
    if following_tokens < 0:
        raise ValueError("following_tokens must be nonnegative")
    left, right = base["tokens"], alternative["tokens"]
    prefix = 0
    while prefix < min(len(left), len(right)) and left[prefix] == right[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(left), len(right)) - prefix and left[-suffix - 1] == right[-suffix - 1]:
        suffix += 1
    ends = [min(len(t), len(t) - suffix + following_tokens) for t in (left, right)]
    windows = [max(1, e - prefix) for e in ends]
    result = {"common_prefix_tokens": prefix, "changed_window_tokens": windows}
    conditions = ["audio"]
    if "silence_logprobs" in base or "silence_logprobs" in alternative:
        conditions.append("silence")
    for condition in conditions:
        values = [row[f"{condition}_logprobs"] for row in (base, alternative)]
        for t, v in zip((left, right), values):
            if len(t) != len(v) or not all(math.isfinite(p) and p <= 0 for p in v):
                raise ValueError("invalid forced token log probabilities")
        totals = [sum(v) for v in values]
        local = [sum(v[prefix:e]) for v, e in zip(values, ends)]
        result[f"{condition}_full_delta"] = totals[1] - totals[0]
        result[f"{condition}_local_delta"] = local[1] - local[0]
        result[f"{condition}_mean_delta"] = local[1] / windows[1] - local[0] / windows[0]
    if "silence" in conditions:
        for kind in ("full", "local", "mean"):
            result[f"cancelled_{kind}_delta"] = (
                result[f"audio_{kind}_delta"] - result[f"silence_{kind}_delta"]
            )
    return result


@dataclass
class ForcedWhisperScorer:
    """Borrow a loaded faster-whisper backend for one guarded utterance."""

    backend: object
    batch_size: int = 4

    def score(self, audio: np.ndarray, texts: list[str], *, include_silence: bool = True) -> dict:
        from faster_whisper.tokenizer import Tokenizer

        audio = np.asarray(audio)
        if (
            audio.ndim != 1
            or audio.dtype.kind != "f"
            or not 0 < audio.size <= 30 * 16000
            or not np.isfinite(audio).all()
        ):
            raise ValueError("expected finite floating mono 16 kHz audio, (0,30] seconds")
        if not 1 <= self.batch_size <= 8:
            raise ValueError("batch_size must be in [1,8]")
        texts = list(dict.fromkeys(texts))
        tokenizer = Tokenizer(self.backend.hf_tokenizer, True, task="transcribe", language="en")
        tokens = [tokenizer.encode(" " + text.strip()) for text in texts]
        if any(not t or len(t) + len(tokenizer.sot_sequence) + 2 > 448 for t in tokens):
            raise ValueError("empty or overlong forced text")
        started = perf_counter()
        features = self.backend.feature_extractor(np.asarray(audio, dtype=np.float32))
        frames = min(features.shape[-1] - 1, 3000)
        features = features[:, :3000]
        if features.shape[-1] < 3000:
            features = np.pad(features, ((0, 0), (0, 3000 - features.shape[-1])))
        conditions = [("audio", features)]
        if include_silence:
            silence = self.backend.feature_extractor(np.zeros_like(audio, dtype=np.float32))[
                :, :3000
            ]
            if silence.shape[-1] < 3000:
                silence = np.pad(silence, ((0, 0), (0, 3000 - silence.shape[-1])))
            conditions.append(("silence", silence))
        rows = [{"text": text, "tokens": t} for text, t in zip(texts, tokens)]
        encoded = repeated = results = None
        timings = {}
        try:
            for condition, mel in conditions:
                tick = perf_counter()
                # to_cpu permits bounded replication for the teacher-forced batch.
                encoded = self.backend.model.encode(self._storage(mel[None]), to_cpu=True)
                encoded_np = np.array(encoded)
                for first in range(0, len(tokens), self.batch_size):
                    group = tokens[first : first + self.batch_size]
                    repeated = self._storage(np.repeat(encoded_np, len(group), axis=0))
                    results = self.backend.model.align(
                        repeated, tokenizer.sot_sequence, group, frames
                    )
                    for index, result in enumerate(results, first):
                        probabilities = result.text_token_probs
                        if len(probabilities) != len(tokens[index]) or any(
                            not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities
                        ):
                            raise ValueError("invalid CTranslate2 forced probabilities")
                        rows[index][f"{condition}_logprobs"] = [
                            math.log(max(p, 1e-30)) for p in probabilities
                        ]
                    results = repeated = None
                encoded = None
                timings[f"{condition}_ms"] = (perf_counter() - tick) * 1000
        finally:
            encoded = repeated = results = None
        return {
            "scores": rows,
            "timings_ms": timings,
            "latency_ms": (perf_counter() - started) * 1000,
        }

    @staticmethod
    def _storage(value):
        import ctranslate2

        return ctranslate2.StorageView.from_array(np.ascontiguousarray(value))
