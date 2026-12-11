"""Local, target-blind context ranking with an incremental embedding cache.

Only supplied terms can be selected. Query inputs must be pre-dictation context,
never a scoring reference or a list of evaluation targets.
"""

from __future__ import annotations

import hashlib
import math
import re
import sqlite3
import threading
import time
from collections import Counter, OrderedDict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from contextvoice.types import ContextBundle, Term

MODEL_ID = "google/embeddinggemma-2"
MODEL_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
MODEL_SUBDIR = "models/embeddinggemma-2"


def default_model_path() -> Path:
    from contextvoice.config_paths import data_root

    return data_root() / MODEL_SUBDIR


_WORDS = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+", re.ASCII)
_STOP = frozenset(
    [
        "the",
        "a",
        "an",
        "to",
        "of",
        "in",
        "and",
        "or",
        "for",
        "with",
        "is",
        "on",
        "this",
        "that",
        "use",
        "file",
        "files",
    ]
)


def _tokens(text: str) -> set[str]:
    return {x.casefold() for x in _WORDS.findall(text) if x.casefold() not in _STOP}


@lru_cache(maxsize=8192)
def _pattern(term: str):
    return re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)


def _contains(text: str, term: str) -> bool:
    return bool(term.strip()) and _pattern(term).search(text) is not None


def _positive_weight(term: Term) -> float:
    return term.weight if math.isfinite(term.weight) and term.weight > 0 else 0.0


class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


class MissingEmbeddings(Exception):
    """Cache-only request needs vectors that have not been prepared."""

    def __init__(self, hits: int, missing: int) -> None:
        self.hits = hits
        self.missing = missing
        super().__init__("embedding cache incomplete")


def _copy_bundle(bundle: ContextBundle) -> ContextBundle:
    return ContextBundle(
        [replace(t, spoken_forms=list(t.spoken_forms)) for t in bundle.terms],
        list(bundle.snippets),
        bundle.summary,
    )


def merge_contexts(*bundles: ContextBundle) -> ContextBundle:
    """Union independently collected repo/live terms before the ranking budget."""
    terms: dict[str, Term] = {}
    for bundle in bundles:
        for term in bundle.terms:
            if term.text in terms:
                previous = terms[term.text]
                terms[term.text] = replace(
                    previous,
                    weight=max(_positive_weight(previous), _positive_weight(term)),
                    spoken_forms=list(dict.fromkeys(previous.spoken_forms + term.spoken_forms)),
                    source=";".join(
                        dict.fromkeys(previous.source.split(";") + term.source.split(";"))
                    ),
                )
            else:
                terms[term.text] = replace(term, spoken_forms=list(term.spoken_forms))
    return ContextBundle(
        list(terms.values()),
        list(dict.fromkeys(s for b in bundles for s in b.snippets))[-24:],
        "\n".join(b.summary for b in bundles if b.summary),
    )


class EmbeddingGemmaEncoder:
    """Plain-text Transformers path: no network, remote code, or extra dependency.

    CPU weights stay warm. CUDA weights exist only inside the shared GPU lock;
    every inference window returns the model to CPU before releasing that lock.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 384,
        gpu_timeout: float = 0,
    ) -> None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("device must be cpu or cuda")
        if batch_size < 1 or max_length < 1:
            raise ValueError("batch_size and max_length must be positive")
        self.model_path = Path(model_path) if model_path is not None else default_model_path()
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.gpu_timeout = gpu_timeout
        self._model = self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        if not (self.model_path / "model.safetensors").is_file():
            raise FileNotFoundError("local EmbeddingGemma 2 weights unavailable")
        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        config = AutoConfig.from_pretrained(self.model_path, local_files_only=True)
        if config.model_type != "embedding_gemma2":
            raise ValueError("expected an EmbeddingGemma 2 checkpoint")
        config.vision_config = None
        config.audio_config = None
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        model = AutoModel.from_pretrained(
            self.model_path, config=config, local_files_only=True, dtype=dtype
        ).eval()
        self._tokenizer, self._model = tokenizer, model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self._load()
        import torch

        from contextvoice.util import gpu_lock

        lock = gpu_lock(timeout=self.gpu_timeout) if self.device == "cuda" else nullcontext()
        vectors = []
        with lock:
            try:
                self._model.to(self.device)
                with torch.inference_mode():
                    for start in range(0, len(texts), self.batch_size):
                        inputs = self._tokenizer(
                            list(texts[start : start + self.batch_size]),
                            padding=True,
                            truncation=True,
                            max_length=self.max_length,
                            return_tensors="pt",
                        ).to(self.device)
                        hidden = self._model(**inputs).last_hidden_state.float()
                        mask = inputs.attention_mask.unsqueeze(-1).float()
                        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                        vectors.append(torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy())
                        del inputs, hidden, mask, pooled
            finally:
                if self.device == "cuda":
                    self._model.to("cpu")
                    torch.cuda.empty_cache()
        return np.concatenate(vectors, axis=0)


@dataclass(frozen=True)
class RankingStats:
    backend: str = "lexical"
    fallback_reason: str | None = None
    candidates: int = 0
    selected: int = 0
    cache_hits: int = 0
    encoded: int = 0
    elapsed_ms: float = 0
    cached_result: bool = False
    cache_misses: int = 0


class ContextRanker:
    """Reuse one instance per service, not per utterance. Inputs are never mutated.

    Messages/files are chronological (newest last). Term vectors are keyed by their
    complete document text, so changed sources, aliases, or snippets invalidate
    only affected entries. The bounded cache also includes query embeddings.
    """

    def __init__(
        self,
        *,
        backend: str = "auto",
        model_path: str | Path | None = None,
        device: str = "cpu",
        encoder: TextEncoder | None = None,
        cache_size: int = 8192,
        gpu_timeout: float = 0,
        cache_path: str | Path | None = None,
        cache_only: bool = False,
    ) -> None:
        if backend not in {"auto", "embedding", "lexical"}:
            raise ValueError("backend must be auto, embedding, or lexical")
        if cache_size < 1:
            raise ValueError("cache_size must be positive")
        self.backend = backend
        self.cache_only = cache_only
        self.encoder = encoder or EmbeddingGemmaEncoder(
            model_path, device=device, gpu_timeout=gpu_timeout
        )
        self.cache_size = cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._results: OrderedDict[str, tuple[ContextBundle, RankingStats]] = OrderedDict()
        self._lock = threading.RLock()
        self.last_stats = RankingStats()
        self._unavailable: str | None = None
        self._db = None
        if cache_path is not None:
            path = Path(cache_path).resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(path, check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS embeddings "
                "(namespace TEXT, key TEXT, vector BLOB, updated INTEGER, "
                "PRIMARY KEY(namespace, key))"
            )
        path = Path(model_path) if model_path is not None else default_model_path()
        config = path / "config.json"
        weights = path / "model.safetensors"
        identity = (
            hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else "missing"
        )
        stamp = str(weights.stat().st_mtime_ns) if weights.is_file() else "missing"
        encoder_type = f"{type(self.encoder).__module__}.{type(self.encoder).__qualname__}"
        length = getattr(self.encoder, "max_length", None)
        self._namespace = f"{MODEL_REVISION}:{identity}:{stamp}:{length}:{encoder_type}:ranking-v1"

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    def clear_cache(self, *, retry_embedding: bool = False) -> None:
        with self._lock:
            self._cache.clear()
            self._results.clear()
            if self._db is not None:
                self._db.execute("DELETE FROM embeddings WHERE namespace=?", (self._namespace,))
                self._db.commit()
            if retry_embedding:
                self._unavailable = None

    def _vectors(self, texts: list[str]) -> tuple[np.ndarray, int, int]:
        if self._db is not None:
            for text in dict.fromkeys(texts):
                if text not in self._cache:
                    key = hashlib.sha256(text.encode()).hexdigest()
                    row = self._db.execute(
                        "SELECT vector FROM embeddings WHERE namespace=? AND key=?",
                        (self._namespace, key),
                    ).fetchone()
                    if row:
                        value = np.frombuffer(row[0], dtype=np.float32).copy()
                        if value.size and np.isfinite(value).all() and np.linalg.norm(value) > 0:
                            self._cache[text] = value
        missing = list(dict.fromkeys(text for text in texts if text not in self._cache))
        hits = len(texts) - sum(text not in self._cache for text in texts)
        if missing and self.cache_only:
            # Fail before encoder.encode(), including model imports/loading.
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            raise MissingEmbeddings(hits, len(missing))
        existing = {text: self._cache[text] for text in texts if text in self._cache}
        values = {}
        # Checkpoint between chunks and release CUDA between short encoder windows.
        for start in range(0, len(missing), 512):
            chunk = missing[start : start + 512]
            encoded = np.asarray(self.encoder.encode(chunk), dtype=np.float32)
            if encoded.ndim != 2 or encoded.shape[0] != len(chunk):
                raise ValueError("invalid embedding shape")
            norms = np.linalg.norm(encoded, axis=1, keepdims=True)
            if not np.isfinite(encoded).all() or not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("nonfinite or zero embeddings")
            chunk_values = dict(zip(chunk, encoded / norms, strict=True))
            values.update(chunk_values)
            self._cache.update(chunk_values)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
            if self._db is not None:
                self._db.executemany(
                    "INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?)",
                    [
                        (
                            self._namespace,
                            hashlib.sha256(text.encode()).hexdigest(),
                            vector.tobytes(),
                            time.time_ns(),
                        )
                        for text, vector in chunk_values.items()
                    ],
                )
                self._db.execute(
                    "DELETE FROM embeddings WHERE rowid NOT IN "
                    "(SELECT rowid FROM embeddings ORDER BY updated DESC LIMIT ?)",
                    (self.cache_size,),
                )
                self._db.commit()
        result = []
        for text in texts:
            value = values[text] if text in values else existing[text]
            self._cache[text] = value
            self._cache.move_to_end(text)
            result.append(value)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return np.stack(result), hits, len(missing)

    def rank_context(
        self,
        ctx: ContextBundle,
        query: str = "",
        top_k: int = 64,
        *,
        recent_messages: Sequence[str] = (),
        recent_files: Sequence[str] = (),
        diff: str = "",
        live_context: ContextBundle | None = None,
    ) -> ContextBundle:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if not isinstance(query, str) or not isinstance(diff, str):
            raise TypeError("query and diff must be strings")
        with self._lock:
            started = time.perf_counter()
            if live_context is not None:
                ctx = merge_contexts(ctx, live_context)
            # A prepared index may be extended by another connection. Cache
            # lexical miss fallbacks, but invalidate them when that index changes.
            index_version = (
                self._db.execute("PRAGMA data_version").fetchone()[0]
                if self.cache_only and self._db is not None
                else None
            )
            identity = repr(
                (
                    index_version,
                    ctx.summary,
                    ctx.snippets,
                    [
                        (t.text, t.spoken_forms, t.weight, t.kind, t.source, t.ipa)
                        for t in ctx.terms
                    ],
                    query,
                    top_k,
                    list(recent_messages),
                    list(recent_files),
                    diff,
                )
            )
            key = hashlib.sha256(identity.encode()).hexdigest()
            if key in self._results:
                result, stats = self._results[key]
                self._results.move_to_end(key)
                self.last_stats = replace(
                    stats,
                    encoded=0,
                    cached_result=True,
                    elapsed_ms=(time.perf_counter() - started) * 1000,
                )
                return _copy_bundle(result)
            result = self._rank(ctx, query, top_k, recent_messages, recent_files, diff)
            # GPU contention can clear between requests: do not memoize a timeout fallback.
            if self.last_stats.fallback_reason != "Timeout":
                self._results[key] = (_copy_bundle(result), self.last_stats)
                while len(self._results) > 16:
                    self._results.popitem(last=False)
            return result

    def _rank(self, ctx, query, top_k, messages, files, diff):
        started = time.perf_counter()
        # Case-sensitive deduplication: Type and type are different written targets.
        terms: dict[str, Term] = {}
        for term in ctx.terms:
            if term.text.strip() and (
                term.text not in terms
                or _positive_weight(term) > _positive_weight(terms[term.text])
            ):
                terms[term.text] = term
        candidates = list(terms.values())
        if not top_k or not candidates:
            self.last_stats = RankingStats(candidates=len(candidates))
            return ContextBundle([], list(ctx.snippets), ctx.summary)
        messages = list(messages)[-8:]
        files = [str(f).replace("\\", "/") for f in list(files)[-16:]]
        # Keep caller query and most recent activity under a fixed text budget.
        activity = "\n".join(
            [
                query[-4000:],
                *[m[-1500:] for m in reversed(messages)],
                "\n".join(reversed(files)),
                diff[-6000:],
            ]
        ).strip()[:12000]
        retrieval_query = activity or (ctx.summary + "\n" + "\n".join(ctx.snippets[-8:]))[:12000]
        doc_tokens = [_tokens(t.text + " " + " ".join(t.spoken_forms)) for t in candidates]
        frequencies = Counter(token for tokens in doc_tokens for token in tokens)
        idf = {token: math.log(1 + len(candidates) / count) for token, count in frequencies.items()}
        q_tokens = _tokens(retrieval_query)
        max_prior = max(math.log1p(_positive_weight(t)) for t in candidates) or 1
        scores = []
        documents = []
        for term, tokens in zip(candidates, doc_tokens, strict=True):
            overlap = sum(idf[x] for x in tokens & q_tokens) / (sum(idf[x] for x in tokens) or 1)
            exact = float(_contains(activity, term.text))
            alias = float(any(_contains(activity, f) for f in term.spoken_forms if len(f) > 2))
            recency = max(
                (
                    0.5 + 0.5 * (i + 1) / len(messages)
                    for i, message in enumerate(messages)
                    if _contains(message, term.text)
                ),
                default=0,
            )
            sources = term.source.replace("\\", "/").split(";")
            file_hit = float(
                any(
                    source.removeprefix("repo:") == path
                    or source.removeprefix("repo:").endswith("/" + path)
                    or path.endswith("/" + source.removeprefix("repo:"))
                    for source in sources
                    if source.startswith("repo:")
                    for path in files
                    if path
                )
            )
            prior = math.log1p(_positive_weight(term)) / max_prior
            # Exact recent mentions dominate topic similarity, which cannot invent a term.
            scores.append(
                2 * exact
                + 0.7 * alias
                + 0.8 * recency
                + 0.65 * file_hit
                + 0.45 * overlap
                + 0.25 * prior
            )
            related = [s[:500] for s in ctx.snippets if _contains(s, term.text)][:2]
            documents.append(
                f"title: {term.text} | text: {term.text}. {'; '.join(term.spoken_forms)}. "
                f"{term.kind}. {term.source[:400]}. {' '.join(related)}"
            )
        backend, reason, hits, encoded_count, misses = "lexical", None, 0, 0, 0
        if retrieval_query.strip() and self.backend != "lexical":
            reason = self._unavailable
            if reason is None:
                try:
                    vectors, hits, encoded_count = self._vectors(
                        ["task: code retrieval | query: " + retrieval_query, *documents]
                    )
                    similarity = vectors[1:] @ vectors[0]
                    scores = [
                        s + 0.6 * max(0, float(c)) for s, c in zip(scores, similarity, strict=True)
                    ]
                    backend = "embeddinggemma-2"
                except Exception as exc:  # noqa: BLE001 - model failures must permit dictation
                    # Never serialize exception text: paths/HTTP errors may contain secrets.
                    reason = type(exc).__name__
                    if isinstance(exc, MissingEmbeddings):
                        hits, misses = exc.hits, exc.missing
                    if reason not in {"Timeout", "MissingEmbeddings"}:
                        self._unavailable = reason
        # Empty activity + empty context keeps the collector's priority order.
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))[:top_k]
        selected = [
            replace(
                candidates[i], weight=1 + scores[i], spoken_forms=list(candidates[i].spoken_forms)
            )
            for i in order
        ]
        self.last_stats = RankingStats(
            backend,
            reason,
            len(candidates),
            len(selected),
            hits,
            encoded_count,
            (time.perf_counter() - started) * 1000,
            cache_misses=misses,
        )
        return ContextBundle(selected, list(ctx.snippets), ctx.summary)


_DEFAULT_RANKER: ContextRanker | None = None
_DEFAULT_LOCK = threading.Lock()


def rank_context(
    ctx: ContextBundle,
    query: str = "",
    top_k: int = 64,
    *,
    service: ContextRanker | None = None,
    recent_messages: Sequence[str] = (),
    recent_files: Sequence[str] = (),
    diff: str = "",
    live_context: ContextBundle | None = None,
) -> ContextBundle:
    """Convenience API; pass a service for explicit lifetime/backend control."""
    global _DEFAULT_RANKER
    if service is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_RANKER is None:
                _DEFAULT_RANKER = ContextRanker()
            service = _DEFAULT_RANKER
    return service.rank_context(
        ctx,
        query,
        top_k,
        recent_messages=recent_messages,
        recent_files=recent_files,
        diff=diff,
        live_context=live_context,
    )
