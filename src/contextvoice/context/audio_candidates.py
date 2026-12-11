"""Opt-in audio/text-phone proposal union. No labels or automatic replacements.

The 576M EmbeddingGemma-2 audio/text variant ranks exact supplied terms at
reference-free raw-word windows. Candidate scores retain the acoustic verifier's
frozen text-proxy feature definition; embedding cosine is never confidence.
"""

from __future__ import annotations

import gc
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

from contextvoice.acoustic_verify.policy import proposals as acoustic_proposals
from contextvoice.fusion import code_suggestions, suggestions
from contextvoice.phonetics.g2p import spoken_text
from contextvoice.types import ContextBundle, Transcript
from contextvoice.util import gpu_lock

from .spoken_candidates import proxy_distance

TOKEN = re.compile(r"[^\W_]+(?:[.'’/_-][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class AudioProposalConfig:
    max_spans: int = 24
    max_span_words: int = 2
    low_probability: float = 0.8
    padding_seconds: float = 0.12
    audio_top_k: int = 3
    phone_top_k: int = 3
    max_terms: int = 128
    batch_size: int = 4
    window_seconds: float = 45

    def __post_init__(self):
        for name, upper in (
            ("max_spans", 48),
            ("max_span_words", 3),
            ("audio_top_k", 5),
            ("phone_top_k", 5),
            ("max_terms", 256),
            ("batch_size", 8),
        ):
            v = getattr(self, name)
            if type(v) is not int or not 1 <= v <= upper:
                raise ValueError(f"invalid {name}")
        for name, lower, upper in (
            ("low_probability", 0, 1),
            ("padding_seconds", 0, 0.6),
            ("window_seconds", 1, 60),
        ):
            v = getattr(self, name)
            if not math.isfinite(v) or not lower <= v <= upper:
                raise ValueError(f"invalid {name}")


def uncertain_spans(raw: Transcript, ctx: ContextBundle, cfg: AudioProposalConfig) -> list[dict]:
    """Find whole content-token windows from raw probabilities and sliding spans.

    Alignment failures produce no new windows; baseline proposals are unaffected.
    Low-probability words rank first, but high-confidence content words also slide
    because confidently wrong ASR terms must remain discoverable.
    """
    if not raw.text or len(raw.text) > 4096 or len(raw.words) > 256:
        return []
    mapped, cursor = [], 0
    for word in raw.words:
        label = word.text.strip()
        start = raw.text.find(label, cursor)
        if (
            not label
            or start < 0
            or not all(math.isfinite(x) for x in (word.start, word.end, word.prob))
        ):
            return []
        if word.start < 0 or word.end <= word.start or not 0 <= word.prob <= 1:
            return []
        mapped.append((start, start + len(label), word))
        cursor = start + len(label)
    tokens = list(TOKEN.finditer(raw.text))
    protected = [
        m.span()
        for t in ctx.terms
        if t.text
        for m in re.finditer(r"(?<!\w)" + re.escape(t.text) + r"(?!\w)", raw.text)
    ]
    result = []
    for first in range(len(tokens)):
        for count in range(1, min(cfg.max_span_words, len(tokens) - first) + 1):
            group = tokens[first : first + count]
            if any(
                not re.fullmatch(r"[ \t]+", raw.text[a.end() : b.start()])
                for a, b in pairwise(group)
            ):
                break
            start, end = group[0].start(), group[-1].end()
            heard = raw.text[start:end]
            parts = spoken_text(heard).casefold().split()
            if not parts or any(p in suggestions._SYNTAX for p in parts) or len("".join(parts)) < 3:
                continue
            if code_suggestions._boundary(raw.text, start, end) or any(
                a < end and b > start for a, b in protected
            ):
                continue
            words = [w for a, b, w in mapped if a < end and b > start]
            if not words:
                continue
            result.append(
                {
                    "start": start,
                    "end": end,
                    "heard": heard,
                    "audio_start": max(0, words[0].start - cfg.padding_seconds),
                    "audio_end": words[-1].end + cfg.padding_seconds,
                    "probability": min(w.prob for w in words),
                    "word_count": count,
                }
            )
    # Prefer uncertain words, then whole short spans, then location. Probabilities
    # are an engine heuristic, never a calibrated correction/selection score.
    result.sort(
        key=lambda s: (
            s["probability"] > cfg.low_probability,
            s["word_count"],
            s["probability"],
            s["start"],
        )
    )
    return [{**s, "span_rank": rank} for rank, s in enumerate(result[: cfg.max_spans])]


@lru_cache(maxsize=32768)
def candidate_features(heard: str, candidate: str, forms: tuple[str, ...]) -> tuple[float, float]:
    distance = min(proxy_distance(heard, f) for f in forms)
    lexical = SequenceMatcher(None, heard.casefold(), candidate.casefold(), autojunk=False).ratio()
    # Match the verifier's frozen score semantics, not audio cosine scaling.
    return distance, 0.85 * (1 - distance) + 0.15 * lexical


def term_forms(term) -> tuple[str, ...]:
    return tuple(dict.fromkeys([term.text, spoken_text(term.text).lower(), *term.spoken_forms]))[:3]


def phone_proposals(raw, ctx, spans, cfg):
    terms = sorted(
        [
            t
            for t in ctx.terms
            if t.text and len(t.text) <= 80 and math.isfinite(t.weight) and t.weight > 0
        ],
        key=lambda t: (-t.weight, t.text),
    )[: cfg.max_terms]
    result = []
    for span in spans:
        ranked = []
        for term in terms:
            forms = term_forms(term)
            if term.text == span["heard"] or suggestions._inflection_change(
                span["heard"].casefold(), spoken_text(term.text).casefold()
            ):
                continue
            distance, similarity = candidate_features(span["heard"], term.text, forms)
            ranked.append((distance, -similarity, term.text, term, similarity))
        ranked.sort(key=lambda p: p[:3])
        for rank, (distance, _, _, term, similarity) in enumerate(ranked[: cfg.phone_top_k], 1):
            p = proposal(span, term, distance, similarity, "phone-window")
            p["source_rank"] = rank
            result.append(p)
    return result


def proposal(span, term, distance, similarity, source):
    return {
        "start": span["start"],
        "end": span["end"],
        "heard": span["heard"],
        "candidate": term.text,
        "phone_distance": float(distance),
        "similarity": float(similarity),
        "weight": term.weight,
        "forms": list(term_forms(term)),
        "span_rank": span.get("span_rank", 0),
        "span_probability": span.get("probability", 1),
        # "broad" admits the added proposal to the frozen policy's existing
        # lane; the source is recorded separately, not claimed to be v3 output.
        "generators": ["broad", source],
        "origin": source,
    }


def union_proposals(*groups):
    merged = {}
    for group in groups:
        for p in group:
            key = p["start"], p["end"], p["candidate"]
            if key not in merged:
                merged[key] = {**p, "generators": list(p["generators"])}
            else:
                merged[key]["generators"] = list(
                    dict.fromkeys([*merged[key]["generators"], *p["generators"]])
                )
    return list(merged.values())


class AudioTermRetriever:
    """Warm CPU residency; every CUDA operation occurs in a bounded shared lease."""

    def __init__(self, config=None, model_path=None):
        self.config = config or AudioProposalConfig()
        if model_path is None:
            from .ranking import default_model_path

            model_path = default_model_path()
        self.model_path = Path(model_path)
        self._model = self._tokenizer = self._features = None
        self.vectors = {}
        self.latencies = []
        self.lease_times = []
        self.parameter_count = None
        self.peak_vram_bytes = 0

    def load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
        from transformers.utils import logging

        torch.set_num_threads(2)
        logging.set_verbosity_error()
        logging.disable_progress_bar()
        cfg = AutoConfig.from_pretrained(self.model_path, local_files_only=True)
        cfg.vision_config = None
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self._features = Gemma4AudioFeatureExtractor.from_pretrained(
            self.model_path, local_files_only=True
        )
        self._model = AutoModel.from_pretrained(
            self.model_path, config=cfg, local_files_only=True, dtype=torch.bfloat16
        ).eval()
        self.parameter_count = sum(p.numel() for p in self._model.parameters())

    @contextmanager
    def lease(self):
        self.load()
        import torch

        with gpu_lock(timeout=-1):
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            try:
                self._model.to("cuda")
                yield start
            finally:
                self.peak_vram_bytes = max(self.peak_vram_bytes, torch.cuda.max_memory_allocated())
                self._model.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()
                self.lease_times.append(perf_counter() - start)

    def _encode(self, batch):
        import torch

        batch = batch.to("cuda")
        if "input_features" in batch:
            batch["input_features"] = batch["input_features"].to(torch.bfloat16)
        with torch.inference_mode():
            hidden = self._model(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1).float()
            vector = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return torch.nn.functional.normalize(vector, dim=-1).cpu().numpy()

    def prepare_terms(self, terms):
        missing = sorted(set(terms) - set(self.vectors))
        cursor = 0
        while cursor < len(missing):
            with self.lease() as start:
                while cursor < len(missing) and perf_counter() - start < self.config.window_seconds:
                    group = missing[cursor : cursor + 24]
                    vectors = self._encode(
                        self._tokenizer(
                            ["title: none | text: " + t for t in group],
                            padding=True,
                            return_tensors="pt",
                        )
                    )
                    self.vectors.update(zip(group, vectors))
                    cursor += len(group)

    def encode_crops(self, crops):
        import torch

        output = []
        cursor = 0
        while cursor < len(crops):
            with self.lease() as start:
                while cursor < len(crops) and perf_counter() - start < self.config.window_seconds:
                    group = crops[cursor : cursor + self.config.batch_size]
                    torch.cuda.synchronize()
                    tick = perf_counter()
                    features = self._features(group, return_tensors="pt")
                    placeholders = []
                    for mask in features["input_features_mask"]:
                        for _ in range(2):
                            length = (len(mask) + 2 - 3) // 2 + 1
                            mask = mask[::2][:length]
                        placeholders.append(
                            self._tokenizer.boa_token
                            + self._tokenizer.audio_token * int(mask.sum())
                            + self._tokenizer.eoa_token
                        )
                    batch = self._tokenizer(placeholders, padding=True, return_tensors="pt")
                    batch.update(features)
                    output.extend(self._encode(batch))
                    torch.cuda.synchronize()
                    self.latencies.append(
                        {
                            "spans": len(group),
                            "batch_ms": (perf_counter() - tick) * 1000,
                            "durations": [len(c) / 16000 for c in group],
                        }
                    )
                    cursor += len(group)
        return output

    def rank(self, raw, ctx, spans, vectors):
        terms = sorted(
            [t for t in ctx.terms if t.text in self.vectors and t.weight > 0],
            key=lambda t: (-t.weight, t.text),
        )[: self.config.max_terms]
        if not terms:
            return []
        matrix = np.stack([self.vectors[t.text] for t in terms])
        result = []
        for span, vector in zip(spans, vectors):
            scores = matrix @ vector
            order = sorted(range(len(terms)), key=lambda i: (-float(scores[i]), terms[i].text))
            kept = 0
            for index in order:
                term = terms[index]
                if term.text == span["heard"] or suggestions._inflection_change(
                    span["heard"].casefold(), spoken_text(term.text).casefold()
                ):
                    continue
                distance, similarity = candidate_features(
                    span["heard"], term.text, term_forms(term)
                )
                p = proposal(span, term, distance, similarity, "audio-window")
                p["embedding_cosine"] = float(scores[index])
                p["source_rank"] = kept + 1
                result.append(p)
                kept += 1
                if kept >= self.config.audio_top_k:
                    break
        return result

    def propose(self, audio, raw, ctx):
        """Standalone proposal API; call before acquiring a Whisper scoring session."""
        spans = uncertain_spans(raw, ctx, self.config)
        self.prepare_terms([t.text for t in ctx.terms])
        crops = [audio[int(s["audio_start"] * 16000) : int(s["audio_end"] * 16000)] for s in spans]
        if any(len(c) < 320 for c in crops):
            spans = [s for s, c in zip(spans, crops) if len(c) >= 320]
            crops = [c for c in crops if len(c) >= 320]
        vectors = self.encode_crops(crops) if crops else []
        return union_proposals(
            acoustic_proposals(raw, ctx),
            phone_proposals(raw, ctx, spans, self.config),
            self.rank(raw, ctx, spans, vectors),
        )

    def close(self):
        self._model = self._tokenizer = self._features = None
        gc.collect()


def gate_proposals(
    proposed,
    *,
    max_spans=24,
    max_probability=0.7,
    top_k=3,
    min_audio_cosine=0.75,
    sources=("phone", "audio"),
):
    """Apply a DEV-frozen proposer gate while preserving original acoustic offers."""
    result = []
    for p in proposed:
        origin = p.get("origin")
        if origin is None:
            result.append(p)
            continue
        wanted = origin.split("-")[0]
        if (
            wanted not in sources
            or p.get("span_rank", 0) >= max_spans
            or p.get("source_rank", 1) > top_k
        ):
            continue
        if p.get("span_probability", 1) > max_probability:
            continue
        if wanted == "audio" and p.get("embedding_cosine", -1) < min_audio_cosine:
            continue
        result.append(p)
    return result
