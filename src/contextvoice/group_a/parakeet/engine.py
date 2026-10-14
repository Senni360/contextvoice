"""Native NeMo TDT phrase boosting, with the existing ONNX engine as comparator.

Only caller-supplied preceding context enters decoding. References and target
annotations deliberately have no argument in this interface.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np

from contextvoice.asr._common import LazyEngine, validated_audio
from contextvoice.asr.parakeet import ParakeetEngine
from contextvoice.types import ContextBundle, Transcript


def boost_phrases(ctx: ContextBundle | None, limit: int = 64) -> list[str]:
    if limit < 1:
        raise ValueError("positive phrase limit required")
    if ctx is None:
        return []
    ordered = sorted(ctx.terms, key=lambda t: (-t.weight, t.text))
    return list(dict.fromkeys(t.text.strip() for t in ordered
                             if t.text.strip() and len(t.text) <= 100))[:limit]


def decoding_config(base, phrases: list[str], alpha: float):
    """Build the documented TDT greedy-batch GPU-PB configuration."""
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError("boost alpha must be finite and nonnegative")
    from omegaconf import OmegaConf, open_dict

    cfg = copy.deepcopy(base)
    with open_dict(cfg):
        cfg.strategy = "greedy_batch"
        cfg.preserve_alignments = False
        cfg.compute_timestamps = False
        cfg.greedy = OmegaConf.merge(cfg.get("greedy", {}), {
            "loop_labels": True,
            "use_cuda_graph_decoder": False,
            "boosting_tree_alpha": alpha if phrases else 0.0,
            "boosting_tree": {
                "key_phrases_list": phrases or None,
                "context_score": 1.0,
                "depth_scaling": 2.0,
                "use_triton": False,
            },
        })
    return cfg


class NeMoBoostedParakeet(LazyEngine):
    """First-pass token-score fusion; not a transcript replacement stage.

    Every load, configuration, inference and release uses LazyEngine's shared
    gpu_lock. The experiment runner additionally bounds whole-process leases.
    """
    name = "parakeet-nemo-gpu-pb"
    supports_context = True

    def __init__(self, model_path: str | Path, *, alpha: float = 0.0,
                 lock_timeout: float = 5, phrase_limit: int = 64):
        super().__init__("cuda", lock_timeout)
        self.model_path = Path(model_path)
        self.alpha = alpha
        self.phrase_limit = phrase_limit
        self._last_config = None
        self._base_config = None
        self.last_timings = {}

    def _load_backend(self):
        import torch
        from nemo.collections.asr.models import ASRModel

        torch.set_num_threads(2)
        model = ASRModel.restore_from(str(self.model_path), map_location="cpu")
        model.eval().to("cuda")
        self._base_config = copy.deepcopy(model.cfg.decoding)
        self._last_config = None
        return model

    def _release(self):
        self._base_config = None
        self._last_config = None
        super()._release()
        import torch
        torch.cuda.empty_cache()

    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript:
        audio = validated_audio(audio)
        if not audio.size:
            return self._empty()
        import torch

        with self._call():
            model = self._ensure_backend()
            phrases = boost_phrases(ctx, self.phrase_limit) if self.alpha else []
            torch.cuda.synchronize()
            start = time.perf_counter()
            key = (self.alpha, tuple(phrases))
            if key != self._last_config:
                model.change_decoding_strategy(decoding_config(self._base_config, phrases, self.alpha))
                self._last_config = key
            torch.cuda.synchronize()
            configured = time.perf_counter()
            texts = []
            # Bound memory and preserve the existing engine's 20-second chunk policy.
            with torch.inference_mode():
                for first in range(0, len(audio), 320000):
                    result = model.transcribe(audio=[audio[first:first + 320000]],
                                              batch_size=1, return_hypotheses=False,
                                              verbose=False)
                    if isinstance(result, tuple):
                        result = result[0]
                    text = result[0]
                    texts.append(text if isinstance(text, str) else text.text)
            torch.cuda.synchronize()
            end = time.perf_counter()
            self.last_timings = {"configure_ms": (configured - start) * 1000,
                                 "decode_ms": (end - configured) * 1000,
                                 "total_warm_ms": (end - start) * 1000}
            return Transcript(text=" ".join(texts), engine=self.name,
                              latency_ms=self.last_timings["total_warm_ms"])


def onnx_comparator() -> ParakeetEngine:
    """Reuse the production adapter unchanged; its context support is false."""
    return ParakeetEngine(device="cuda", lock_timeout=5, cpu_threads=2)
