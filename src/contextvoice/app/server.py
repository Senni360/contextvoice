"""Loopback HTTP API. Raw audio bodies avoid multipart and temporary recording files."""

import asyncio
import inspect
import io
import math
import re
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlsplit

from .pipeline import (
    CloudNotAllowed,
    ComponentUnavailable,
    ConfigurationError,
    Pipeline,
    PipelineError,
    PipelineOptions,
    create_pipeline,
    read_audio,
    validate_duration_limit,
)
from .worker import PipelineWorker


class LiveContextRanking:
    """One delayed CPU ranker service, shared across thread selections."""

    def __init__(self, mode="none", factory=None):
        if mode not in {"none", "lexical", "embedding"}:
            raise ConfigurationError("context_ranking must be none, lexical, or embedding")
        self.mode, self.factory = mode, factory
        self._service = None
        self._lock = threading.RLock()

    def rank(self, bundle, *, top_k, messages, files):
        if self.mode == "none":
            return bundle, {"ranking": "none", "ranking_backend": "none"}
        with self._lock:
            if self._service is None:
                factory = self.factory
                if factory is None:
                    from contextvoice.context.ranking import ContextRanker

                    factory = ContextRanker
                # A retained ASR worker may own gpu_lock on another thread.
                self._service = factory(backend=self.mode, device="cpu")
            ranked = self._service.rank_context(
                bundle, query="", top_k=top_k, recent_messages=messages, recent_files=files
            )
            stats = getattr(self._service, "last_stats", None)
            backend = getattr(stats, "backend", None)
            return ranked, {
                "ranking": self.mode,
                "ranking_backend": backend if backend in {"lexical", "embedding"} else None,
                "ranking_fallback": bool(getattr(stats, "fallback_reason", None)),
                "context_top_k": top_k,
                "ranking_device": "cpu",
            }

    def close(self):
        with self._lock:
            service, self._service = self._service, None
        close = getattr(service, "close", None)
        if callable(close):
            close()


class LiveT3Context:
    """Refresh the read-only collector on demand; never equate recency with UI focus.

    Kept at the app boundary so the pipeline/context-cache contracts stay unchanged.
    """

    def __init__(
        self,
        *,
        follow_t3=False,
        thread_id=None,
        provider_factory=None,
        context_ranking="none",
        context_top_k=64,
        ranker_factory=None,
        ranking_service=None,
    ):
        if not isinstance(follow_t3, bool):
            raise ConfigurationError("follow_t3 must be a boolean")
        if thread_id is not None and (not isinstance(thread_id, str) or not thread_id.strip()):
            raise ConfigurationError("t3_thread must be a nonempty thread ID")
        self.enabled = follow_t3 or thread_id is not None
        self.thread_id = thread_id
        self.provider_factory = provider_factory
        if (
            isinstance(context_top_k, bool)
            or not isinstance(context_top_k, int)
            or context_top_k < 0
        ):
            raise ConfigurationError("context_top_k must be a nonnegative integer")
        self.context_ranking, self.context_top_k = context_ranking, context_top_k
        self._owns_ranker = ranking_service is None
        self._ranking_service = ranking_service or LiveContextRanking(
            context_ranking, ranker_factory
        )
        self._provider = None
        self._closed = False
        self._lock = threading.Lock()
        self._metadata = self._initial_metadata()

    def _initial_metadata(self):
        return {
            "source": "t3" if self.enabled else "manual",
            "status": "pending" if self.enabled else "disabled",
            "selection": ("explicit_thread" if self.thread_id else "inferred_recent_thread")
            if self.enabled
            else None,
            "thread_id": self.thread_id,
            "ui_active_verified": False,
            "ranking": self.context_ranking,
        }

    @property
    def metadata(self):
        with self._lock:
            return dict(self._metadata)

    def close(self):
        with self._lock:
            self._closed = True
            provider, self._provider = self._provider, None
        close = getattr(provider, "close", None)
        if callable(close):
            close()
        if self._owns_ranker:
            self._ranking_service.close()

    def prepare(
        self,
        pipeline,
        *,
        repo=None,
        markdown=None,
        chat=None,
        refresh=False,
        prepare_context=None,
    ):
        from contextvoice.types import ContextBundle

        started = time.perf_counter()
        try:
            with self._lock:
                if self._closed:
                    raise ValueError("T3 context is closed")
                if self._provider is None:
                    factory = self.provider_factory
                    if factory is None:
                        from contextvoice.context.t3 import T3ContextProvider

                        factory = T3ContextProvider
                    self._provider = factory(thread_id=self.thread_id)
                provider = self._provider
            snapshot = provider.snapshot()
            captured_at = time.monotonic()

            def field(name, default=None):
                return (
                    snapshot.get(name, default)
                    if isinstance(snapshot, dict)
                    else getattr(snapshot, name, default)
                )

            bundle = field("context")
            selected = field("thread_id")
            if (
                not isinstance(bundle, ContextBundle)
                or not isinstance(selected, str)
                or not selected
            ):
                raise ValueError("Missing T3 context")
            if self.thread_id is not None and selected != self.thread_id:
                raise ValueError("Collector selected a different thread")
            # The provider deliberately collects chat/files only. Repository scans
            # use the normal bounded app cache, with an explicit repo override.
            selected_repo = repo or field("project_path")
            messages = field("messages", []) or []
            files = field("touched_files", []) or []
            if selected_repo or markdown or chat:
                inputs = {
                    "repo": selected_repo,
                    "markdown": markdown,
                    "chat": chat,
                    "refresh": refresh,
                }
                optional = {
                    "context_revision": ("t3-project", selected, str(selected_repo)),
                    "context_files": [str(Path(selected_repo) / path) for path in files]
                    if selected_repo
                    else files,
                }
                parameters = inspect.signature(pipeline.prepare_context).parameters
                inputs.update(
                    {name: value for name, value in optional.items() if name in parameters}
                )
                extra, _ = (prepare_context or pipeline.prepare_context)(**inputs)
                terms = {term.text: term for term in bundle.terms}
                for term in extra.terms:
                    if term.text not in terms or term.weight > terms[term.text].weight:
                        terms[term.text] = term
                bundle = ContextBundle(
                    terms=list(terms.values()),
                    snippets=[*bundle.snippets, *extra.snippets],
                    summary="\n".join(filter(None, [bundle.summary, extra.summary])),
                )
            candidate_count = len(bundle.terms)
            recent_messages = []
            for message in messages:
                text = (
                    message
                    if isinstance(message, str)
                    else (
                        message.get("text", "")
                        if isinstance(message, dict)
                        else getattr(message, "text", "")
                    )
                )
                if isinstance(text, str):
                    recent_messages.append(text)
            bundle, ranking_metadata = self._ranking_service.rank(
                bundle,
                top_k=self.context_top_k,
                messages=recent_messages,
                files=files,
            )
            if not isinstance(bundle, ContextBundle):
                raise TypeError("Ranker must return ContextBundle")
            metadata = {
                **self._initial_metadata(),
                "status": "ready",
                "thread_id": selected,
                "project_path": str(field("project_path")) if field("project_path") else None,
                "message_count": len(messages),
                "touched_file_count": len(files),
                "term_count": len(bundle.terms),
                "candidate_term_count": candidate_count,
                "revision": field("revision") or None,
                **ranking_metadata,
                "refresh_ms": round((time.perf_counter() - started) * 1000, 3),
                "_captured_at": captured_at,
            }
        except Exception:  # noqa: BLE001 - collector errors may contain private conversation data
            with self._lock:
                self._metadata = {**self._initial_metadata(), "status": "unavailable"}
            raise ComponentUnavailable(
                "T3 context unavailable; check the thread, collector, and ranking configuration. Nothing transcribed."
            ) from None
        with self._lock:
            self._metadata = metadata
        return bundle, metadata


class PreparedT3Context:
    """One background job and bounded caches; audio never waits for a snapshot.

    Only this thread creates/uses providers and CPU rankers. Repository preparation
    is dispatched to the existing model owner, before its inference GPU section.
    """

    def __init__(
        self,
        pipeline,
        worker,
        *,
        live,
        max_age=30.0,
        refresh_interval=5.0,
        provider_factory=None,
        ranker_factory=None,
        capacity=8,
    ):
        for name, value in (("max_age", max_age), ("refresh_interval", refresh_interval)):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ConfigurationError(f"T3 context {name} must be a finite positive number")
        self.pipeline, self.worker, self.live = pipeline, worker, live
        self.max_age, self.refresh_interval = float(max_age), float(refresh_interval)
        self.provider_factory, self.ranker_factory = provider_factory, ranker_factory
        self.capacity = capacity
        self._entries = OrderedDict()
        self._contexts = OrderedDict()
        self._services = {}
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    def key(
        self,
        *,
        follow=None,
        thread=None,
        ranking=None,
        top_k=None,
        repo=None,
        markdown=None,
        chat=None,
    ):
        enabled = self.live.enabled if follow is None else follow
        thread = (
            thread if thread is not None else (self.live.thread_id if follow is not False else None)
        )
        enabled = enabled or thread is not None
        ranking = self.live.context_ranking if ranking is None else ranking
        top_k = self.live.context_top_k if top_k is None else top_k
        if not isinstance(enabled, bool) or (
            thread is not None and (not isinstance(thread, str) or not thread.strip())
        ):
            raise ConfigurationError("t3_thread must be a nonempty thread ID")
        if ranking not in {"none", "lexical", "embedding"}:
            raise ConfigurationError("context_ranking must be none, lexical, or embedding")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
            raise ConfigurationError("context_top_k must be a nonnegative integer")
        if not enabled:
            return None
        return (
            thread,
            ranking,
            top_k,
            str(repo) if repo else None,
            tuple(str(path) for path in markdown or []),
            str(chat) if chat else None,
        )

    def start(self, key=None):
        with self._lock:
            if self._stop.is_set():
                raise ComponentUnavailable("T3 context refresher is closed")
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="contextvoice-context", daemon=True
                )
                self._thread.start()
        if key is not None:
            self.request(key)

    def request(self, key, *, refresh=False):
        """Coalesce refresh requests, including while this key is in flight."""
        if key is None:
            return
        self.start()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = {
                    "bundle": None,
                    "metadata": {},
                    "captured": None,
                    "due": 0,
                    "preparing": False,
                    "error": False,
                    "refresh": refresh,
                }
                self._entries[key] = entry
                while len(self._entries) > self.capacity:
                    self._entries.popitem(last=False)
            else:
                self._entries.move_to_end(key)
                if refresh and not entry["preparing"]:
                    entry["due"], entry["refresh"] = 0, True
        self._wake.set()

    def status(self, key):
        if key is None:
            return self.live.metadata
        with self._lock:
            entry = self._entries.get(key)
            age = (
                None
                if not entry or entry["captured"] is None
                else max(0, time.monotonic() - entry["captured"])
            )
            available = age is not None and age <= self.max_age and entry["bundle"] is not None
            state = "ready" if available else ("stale" if age is not None else "not_ready")
            return {
                "source": "t3",
                "selection": "explicit_thread" if key[0] else "inferred_recent_thread",
                "thread_id": key[0],
                "ui_active_verified": False,
                "ranking": key[1],
                **(entry["metadata"] if entry else {}),
                "status": state,
                "preparing": bool(entry and entry["preparing"]),
                "refresh_status": "unavailable"
                if entry and entry["error"]
                else ("preparing" if entry and entry["preparing"] else "idle"),
                "age_seconds": round(age, 3) if age is not None else None,
                "max_age_seconds": self.max_age,
                "prepared": available,
            }

    def consume(self, key, *, refresh=False):
        started = time.perf_counter()
        self.request(key, refresh=refresh)
        with self._lock:
            metadata = self.status(key)
            if not metadata["prepared"]:
                raise ComponentUnavailable(
                    f"T3 context {metadata['status']}; preparation runs in the background. "
                    "Check /health or POST /context/refresh with the same thread/source options, "
                    "then retry when ready. Nothing transcribed."
                )
            # Refresh publishes a new bundle atomically; retained bundles are not
            # mutated. Keep only lookup/status under the lock so copying a large
            # context cannot delay another hotkey or the background publisher.
            prepared_bundle = self._entries[key]["bundle"]
        bundle = deepcopy(prepared_bundle)
        metadata["consume_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return bundle, metadata

    def _run(self):
        try:
            while not self._stop.is_set():
                with self._lock:
                    job = next(
                        (
                            (key, entry)
                            for key, entry in self._entries.items()
                            if entry["due"] <= time.monotonic()
                        ),
                        None,
                    )
                    if job:
                        key, entry = job
                        entry["preparing"] = True
                if not job:
                    self._wake.wait(min(self.refresh_interval, 0.5))
                    self._wake.clear()
                    continue
                try:
                    thread, ranking, top_k, repo, markdown, chat = key
                    with self._lock:
                        if self._stop.is_set():
                            break
                        context = self._contexts.get(thread)
                        if context is None:
                            context = LiveT3Context(
                                follow_t3=True,
                                thread_id=thread,
                                provider_factory=self.provider_factory,
                                ranking_service=self.live._ranking_service,
                            )
                            self._contexts[thread] = context
                        self._contexts.move_to_end(thread)
                        expired = (
                            self._contexts.popitem(last=False)[1]
                            if len(self._contexts) > self.capacity
                            else None
                        )
                    if expired:
                        expired.close()
                    if ranking not in self._services:
                        self._services[ranking] = LiveContextRanking(ranking, self.ranker_factory)
                    context.context_ranking, context.context_top_k = ranking, top_k
                    context._ranking_service = self._services[ranking]
                    bundle, metadata = context.prepare(
                        self.pipeline,
                        repo=repo,
                        markdown=list(markdown),
                        chat=chat,
                        refresh=entry["refresh"],
                        prepare_context=lambda **inputs: self.worker.call(
                            "prepare_context", **inputs
                        ),
                    )
                    captured = metadata.pop("_captured_at")
                    with self._lock:
                        if not self._stop.is_set() and self._entries.get(key) is entry:
                            entry.update(
                                bundle=bundle, metadata=metadata, captured=captured, error=False
                            )
                except Exception:  # noqa: BLE001 - never expose collector payloads
                    with self._lock:
                        entry["error"] = True
                finally:
                    with self._lock:
                        entry.update(
                            preparing=False,
                            refresh=False,
                            due=time.monotonic() + self.refresh_interval,
                        )
        finally:
            for context in list(self._contexts.values()):
                context.close()
            for service in self._services.values():
                service.close()

    def close(self):
        self._stop.set()
        self._wake.set()
        with self._lock:
            contexts, thread = list(self._contexts.values()), self._thread
        # Bounded collectors signal cancellation before waiting for their snapshot lock.
        for context in contexts:
            context.close()
        if thread:
            thread.join()
        with self._lock:
            self._entries.clear()


def t3_result_payload(result, metadata):
    """Expose selection/counts, never echo live chat snippets or summary in JSON."""
    payload = result.to_dict()
    payload["context"] = {"terms": [], "snippets": [], "summary": ""}
    payload["context_metadata"] = {
        key: value for key, value in metadata.items() if not key.startswith("_")
    }
    payload["timings_ms"] = {
        **payload["timings_ms"],
        "t3_context": metadata.get("consume_ms", metadata.get("refresh_ms", 0)),
        "total": payload["timings_ms"].get("total", 0)
        + metadata.get("consume_ms", metadata.get("refresh_ms", 0)),
    }
    return payload


def _cloud_asr(options, engine=None):
    """Cloud adapters advertise requires_cloud; also recognize built-in CLI choices."""
    name = options.asr.lower()
    return (
        bool(getattr(engine, "requires_cloud", False) or getattr(engine, "is_cloud", False))
        or name in {"cloud", "gemini", "gemini-audio", "gemini-lite", "hybrid", "openai", "openai-transcribe", "openrouter", "cloud-chunks"}
        or name.startswith("contextvoice.asr.cloud:")
    )


def _check_server_cloud(options, engine=None):
    if _cloud_asr(options, engine) and not options.allow_cloud:
        raise CloudNotAllowed("Cloud ASR requires explicit --allow-cloud / allow_cloud=true.")
    if (
        getattr(options, "decision", "none") == "llm"
        and not options.model.startswith("ollama/")
        and not options.allow_cloud
    ):
        raise CloudNotAllowed(
            "Cloud LLM decision requires explicit --allow-cloud / allow_cloud=true."
        )


def _loopback_authority(url: str, *, origin: bool = False) -> tuple[str, str, int] | None:
    """Parse a literal loopback authority without DNS lookup or permissive URL repair."""
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in url
    ):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not re.fullmatch(
            r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", parsed.netloc, re.IGNORECASE
        ):
            return None
        # Even empty query/fragment delimiters and a trailing slash are not an Origin.
        if origin and (parsed.path or "?" in url or "#" in url):
            return None
        port = parsed.port
        if port == 0:
            return None
        return (
            parsed.scheme,
            parsed.hostname,
            port if port is not None else (443 if parsed.scheme == "https" else 80),
        )
    except ValueError:
        return None


def _console_directory() -> Path | None:
    """Prefer checkout assets, with a wheel-local fallback; an API-only install is valid."""
    module = Path(__file__).resolve()
    for directory in (module.parents[3] / "web", module.parents[1] / "web"):
        if (directory / "index.html").is_file():
            return directory
    return None


def create_app(
    pipeline: Pipeline | None = None,
    *,
    options: PipelineOptions | None = None,
    token: str | None = None,
    max_audio_bytes: int = 32 * 1024 * 1024,
    max_duration_seconds: float = 60.0,
    follow_t3: bool = False,
    t3_thread: str | None = None,
    t3_provider_factory: Any = None,
    warmup: bool = False,
    context_ranking: str = "none",
    context_top_k: int = 64,
    context_ranker_factory: Any = None,
    t3_context_max_age: float = 30.0,
    t3_context_refresh_interval: float = 5.0,
    context_session_store: Any = None,
) -> Any:
    """Build a testable FastAPI app. Engine selection is server-owned, never request-owned."""
    try:
        from fastapi import FastAPI, HTTPException, Query, Request
        from fastapi.responses import JSONResponse, PlainTextResponse
        from starlette.concurrency import run_in_threadpool
        from starlette.staticfiles import StaticFiles
    except ImportError as exc:
        raise ComponentUnavailable("Server requires fastapi and uvicorn.") from exc
    validate_duration_limit(max_duration_seconds, name="max_duration_seconds / --max-seconds")
    if (
        isinstance(max_audio_bytes, bool)
        or not isinstance(max_audio_bytes, int)
        or max_audio_bytes <= 0
    ):
        raise ConfigurationError("max_audio_bytes must be a positive integer")
    if token is not None and (
        not isinstance(token, str) or not token or any(not 33 <= ord(c) <= 126 for c in token)
    ):
        raise ConfigurationError("Bearer token must contain only visible ASCII characters")
    if pipeline is not None and options is not None:
        raise ValueError("Pass pipeline or options, not both")
    ranking_services = {
        context_ranking: LiveContextRanking(context_ranking, context_ranker_factory)
    }
    live_context = LiveT3Context(
        follow_t3=follow_t3,
        thread_id=t3_thread,
        provider_factory=t3_provider_factory,
        context_ranking=context_ranking,
        context_top_k=context_top_k,
        ranking_service=ranking_services[context_ranking],
    )
    owned = pipeline is None
    _check_server_cloud(
        pipeline.options if pipeline is not None else (options or PipelineOptions())
    )
    pipeline = pipeline or create_pipeline(options)
    _check_server_cloud(pipeline.options, getattr(pipeline, "asr", None))
    if warmup and not pipeline.options.keep_model_loaded:
        raise ConfigurationError("--warmup requires --warm-model / keep_model_loaded=true")
    gate = asyncio.Lock()
    worker = PipelineWorker(pipeline, close_pipeline=owned)
    prepared = PreparedT3Context(
        pipeline,
        worker,
        live=live_context,
        max_age=t3_context_max_age,
        refresh_interval=t3_context_refresh_interval,
        provider_factory=t3_provider_factory,
        ranker_factory=context_ranker_factory,
    )
    default_key = prepared.key()

    @asynccontextmanager
    async def lifespan(app: Any):
        try:
            if default_key is not None:
                prepared.start(default_key)
            if warmup:
                if not callable(getattr(pipeline, "warmup", None)):
                    raise ComponentUnavailable("Startup warmup requires Pipeline.warmup().")
                await worker.acall("warmup")
            yield
        finally:
            try:
                await streams.close()
                await run_in_threadpool(prepared.close)
            finally:
                try:
                    await run_in_threadpool(worker.close)
                finally:
                    await run_in_threadpool(live_context.close)
                    for service in ranking_services.values():
                        await run_in_threadpool(service.close)
                    close_sessions = getattr(context_session_store, "close", None)
                    if callable(close_sessions):
                        await run_in_threadpool(close_sessions)

    app = FastAPI(
        title="ContextVoice local API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.state.pipeline = pipeline
    app.state.worker = worker
    app.state.t3_context = live_context
    app.state.prepared_t3_context = prepared
    try:
        from .context_session import ContextSessionStore, install_context_session_routes
    except ModuleNotFoundError as exc:
        if exc.name != "contextvoice.app.context_session":
            raise
    else:
        context_session_store = context_session_store or ContextSessionStore()
        install_context_session_routes(app, context_session_store)
    app.state.context_session_store = context_session_store
    from .review_memory import ReviewTickets, install_review_routes

    memory = pipeline.personal_memory() if pipeline.options.personal_memory is not None else None
    reviews = ReviewTickets(memory)
    install_review_routes(app, reviews)
    app.state.review_tickets = reviews
    from .product_stream import StreamManager, install_stream_routes

    streams = StreamManager(pipeline, gate, max_duration_seconds, worker)
    install_stream_routes(app, streams, worker=worker, sessions=context_session_store,
                          reviews=reviews, prepared=prepared, max_bytes=max_audio_bytes)
    app.state.stream_manager = streams

    @app.middleware("http")
    async def local_access(request: Request, call_next):
        # Origin is a browser boundary, never authorization. Native clients omit it.
        origins = request.headers.getlist("origin")
        allowed = not origins
        if len(origins) == 1 and len(request.headers.getlist("host")) == 1:
            origin_authority = _loopback_authority(origins[0], origin=True)
            # Validate raw Host too: a slash/query in Host must not become a URL path.
            host_authority = _loopback_authority(
                f"{request.scope['scheme']}://{request.headers['host']}", origin=True
            )
            allowed = (
                origin_authority is not None
                and origin_authority == host_authority
                and origin_authority == _loopback_authority(str(request.url))
            )
        if not allowed:
            response = JSONResponse(
                {"detail": "Browser origin must match this literal loopback server."},
                status_code=403,
            )
        elif token:
            supplied = request.headers.getlist("authorization")
            if (
                len(supplied) != 1
                or not supplied[0].isascii()
                or not secrets.compare_digest(supplied[0], f"Bearer {token}")
            ):
                response = JSONResponse({"detail": "Bearer token required."}, status_code=401)
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        path = request.scope["path"]
        if path == "/console" or path.startswith("/console/"):
            response.headers["X-Frame-Options"] = "DENY"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            )
        return response

    @app.get("/health")
    async def health():
        await streams.reap()
        return {
            "status": "ok",
            "local_only": not pipeline.options.allow_cloud
            and not _cloud_asr(pipeline.options, getattr(pipeline, "asr", None)),
            "engines": asdict(pipeline.options),
            "busy": gate.locked(),
            "asr_residency": worker.residency,
            "context_metadata": prepared.status(default_key),
            "context_sessions_available": context_session_store is not None,
            "review_memory_enabled": memory is not None,
            "label_status": "user_gold_pending",
            "asr_language_policy": pipeline.options.asr_language,
            "incremental_asr_enabled": streams.enabled,
        }

    @app.get("/context/status")
    def context_status(
        repo: str | None = None,
        markdown: Annotated[list[str] | None, Query()] = None,
        chat: str | None = None,
        follow_t3: bool | None = None,
        t3_thread: str | None = None,
        context_ranking: str | None = None,
        context_top_k: int | None = None,
    ):
        try:
            key = prepared.key(
                follow=follow_t3,
                thread=t3_thread,
                ranking=context_ranking,
                top_k=context_top_k,
                repo=repo,
                markdown=markdown,
                chat=chat,
            )
        except ConfigurationError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"context_metadata": prepared.status(key)}

    async def transcribe(
        request: Request,
        repo: str | None = None,
        markdown: Annotated[list[str] | None, Query()] = None,
        chat: str | None = None,
        output: str = "json",
        refresh_context: bool = False,
        follow_t3: bool | None = None,
        t3_thread: str | None = None,
        context_ranking: str | None = None,
        context_top_k: int | None = None,
        context_session: str | None = None,
    ):
        if output not in {"plain", "annotated", "json", "raw", "corrected", "agent"}:
            raise HTTPException(422, "output must be plain, annotated, json, raw, corrected, or agent")
        if request.headers.get("content-type", "").split(";", 1)[0].lower() not in {
            "audio/wav",
            "audio/x-wav",
            "audio/flac",
            "audio/x-flac",
            "application/octet-stream",
        }:
            raise HTTPException(
                415, "Send WAV/FLAC bytes with an audio or octet-stream Content-Type"
            )
        try:
            declared_length = int(request.headers.get("content-length", "0"))
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length") from None
        if declared_length > max_audio_bytes:
            raise HTTPException(413, "Audio body exceeds the configured limit")
        if gate.locked():
            raise HTTPException(409, "Transcription busy; retry after the current recording")
        async with gate:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > max_audio_bytes:
                    raise HTTPException(413, "Audio body exceeds the configured limit")
                body.extend(chunk)
            if not body:
                raise HTTPException(422, "Audio body is empty")

            def run():
                import soundfile as sf

                try:
                    info = sf.info(io.BytesIO(body))
                except (RuntimeError, ValueError) as exc:
                    raise PipelineError("Cannot decode audio; provide WAV/FLAC bytes") from exc
                if info.frames / info.samplerate > max_duration_seconds:
                    raise PipelineError("Recording exceeds the configured duration limit")
                audio, sample_rate = read_audio(bytes(body))
                return audio, sample_rate

            try:
                audio, sample_rate = await run_in_threadpool(run)
                kwargs = {}
                metadata = None
                if context_session is not None:
                    if not context_session.strip():
                        raise ConfigurationError("context_session must be a nonempty ID")
                    if (
                        any(
                            value is not None
                            for value in (
                                follow_t3,
                                t3_thread,
                                repo,
                                markdown,
                                chat,
                                context_ranking,
                                context_top_k,
                            )
                        )
                        or refresh_context
                    ):
                        raise ConfigurationError(
                            "context_session cannot be combined with T3, source, ranking, or refresh overrides"
                        )
                    if context_session_store is None:
                        raise ComponentUnavailable(
                            "Context session support unavailable; integrate the context_session module"
                        )
                    started = time.perf_counter()
                    bundle, metadata = context_session_store.get(context_session)
                    metadata = {
                        **metadata,
                        "source": "context_session",
                        "ranking": "none",
                        "ui_active_verified": False,
                        "consume_ms": round((time.perf_counter() - started) * 1000, 3),
                    }
                    kwargs["ctx"] = bundle
                else:
                    key = prepared.key(
                        follow=follow_t3,
                        thread=t3_thread,
                        ranking=context_ranking,
                        top_k=context_top_k,
                        repo=repo,
                        markdown=markdown,
                        chat=chat,
                    )
                    if key is not None:
                        bundle, metadata = prepared.consume(key, refresh=refresh_context)
                        kwargs["ctx"] = bundle
                memory_scope = {}
                selected_repo = (metadata or {}).get("project_path") or repo
                selected_thread = (metadata or {}).get("thread_id") or t3_thread
                if selected_repo:
                    memory_scope["repo"] = str(selected_repo)
                if selected_thread:
                    memory_scope["thread"] = str(selected_thread)
                if memory is not None:
                    kwargs["memory_context"] = memory_scope
                result = await worker.acall(
                    "transcribe",
                    audio,
                    sample_rate,
                    repo=repo,
                    markdown=markdown,
                    chat=chat,
                    refresh_context=refresh_context,
                    **kwargs,
                )
            except CloudNotAllowed as exc:
                raise HTTPException(403, str(exc)) from exc
            except ComponentUnavailable as exc:
                raise HTTPException(503, str(exc)) from exc
            except ImportError:
                raise HTTPException(503, "Required audio dependency is unavailable") from None
            except PipelineError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception:  # noqa: BLE001 - do not expose arbitrary provider payloads
                # Model/provider errors may include credentials or payloads; do not echo them.
                raise HTTPException(
                    500, "Transcription failed; inspect the selected component locally"
                ) from None
            if output == "json":
                payload = t3_result_payload(result, metadata) if metadata else result.to_dict()
                payload["review_result_id"] = reviews.issue(result, memory_scope)
                payload["review_memory_enabled"] = memory is not None
                return JSONResponse(payload)
            headers = {}
            if metadata:
                # No raw IDs in headers: collectors may use arbitrary Unicode thread IDs.
                headers["X-ContextVoice-T3-Selection"] = metadata["selection"]
            try:
                return PlainTextResponse(result.format(output), headers=headers)
            except ComponentUnavailable as exc:
                raise HTTPException(503, str(exc)) from None

    app.post("/transcribe")(transcribe)

    async def refresh_context(
        repo: str | None = None,
        markdown: Annotated[list[str] | None, Query()] = None,
        chat: str | None = None,
        follow_t3: bool | None = None,
        t3_thread: str | None = None,
        context_ranking: str | None = None,
        context_top_k: int | None = None,
    ):
        try:
            key = prepared.key(
                follow=follow_t3,
                thread=t3_thread,
                ranking=context_ranking,
                top_k=context_top_k,
                repo=repo,
                markdown=markdown,
                chat=chat,
            )
            if key is not None:
                prepared.request(key, refresh=True)
                return JSONResponse(
                    {"status": "accepted", "context_metadata": prepared.status(key)},
                    status_code=202,
                )
        except ConfigurationError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ComponentUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if gate.locked():
            raise HTTPException(409, "Transcription busy; retry after the current recording")
        async with gate:
            try:
                bundle, status = await worker.acall(
                    "prepare_context", repo=repo, markdown=markdown, chat=chat, refresh=True
                )
            except ComponentUnavailable as exc:
                raise HTTPException(503, str(exc)) from exc
            except ConfigurationError as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception:  # noqa: BLE001 - do not expose collector context or payloads
                raise HTTPException(500, "Context refresh failed") from None
        return {"status": status, "terms": len(bundle.terms)}

    app.post("/context/refresh")(refresh_context)
    console = _console_directory()
    if console is not None:
        app.mount("/console", StaticFiles(directory=console, html=True), name="console")
    return app
