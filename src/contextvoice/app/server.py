"""Loopback HTTP API. Raw audio bodies avoid multipart and temporary recording files."""

import asyncio
import inspect
import io
import re
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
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


def t3_result_payload(result, metadata):
    """Expose selection/counts, never echo live chat snippets or summary in JSON."""
    payload = result.to_dict()
    payload["context"] = {"terms": [], "snippets": [], "summary": ""}
    payload["context_metadata"] = dict(metadata)
    payload["timings_ms"] = {
        **payload["timings_ms"],
        "t3_context": metadata["refresh_ms"],
        "total": payload["timings_ms"].get("total", 0) + metadata["refresh_ms"],
    }
    return payload


def _cloud_asr(options, engine=None):
    """Cloud adapters advertise requires_cloud; also recognize built-in CLI choices."""
    name = options.asr.lower()
    return (
        bool(getattr(engine, "requires_cloud", False) or getattr(engine, "is_cloud", False))
        or name in {"cloud", "gemini", "gemini-audio", "openai", "openai-transcribe"}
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
    _check_server_cloud(pipeline.options, pipeline.asr)
    if warmup and not pipeline.options.keep_model_loaded:
        raise ConfigurationError("--warmup requires --warm-model / keep_model_loaded=true")
    gate = asyncio.Lock()
    worker = PipelineWorker(pipeline, close_pipeline=owned)
    context_overrides = OrderedDict()

    @asynccontextmanager
    async def lifespan(app: Any):
        try:
            if warmup:
                if not callable(getattr(pipeline, "warmup", None)):
                    raise ComponentUnavailable("Startup warmup requires Pipeline.warmup().")
                await worker.acall("warmup")
            yield
        finally:
            try:
                await run_in_threadpool(worker.close)
            finally:
                for context in [live_context, *context_overrides.values()]:
                    await run_in_threadpool(context.close)
                for service in ranking_services.values():
                    await run_in_threadpool(service.close)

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

    async def request_context(follow, thread, ranking, top_k):
        if follow is None and thread is None and ranking is None and top_k is None:
            return live_context
        ranking = live_context.context_ranking if ranking is None else ranking
        top_k = live_context.context_top_k if top_k is None else top_k
        if ranking not in ranking_services:
            ranking_services[ranking] = LiveContextRanking(ranking, context_ranker_factory)
        context = LiveT3Context(
            follow_t3=live_context.enabled if follow is None else follow,
            thread_id=thread
            if thread is not None
            else (live_context.thread_id if follow is not False else None),
            provider_factory=t3_provider_factory,
            context_ranking=ranking,
            context_top_k=top_k,
            ranking_service=ranking_services[ranking],
        )
        key = (context.thread_id, ranking, top_k)
        if context.enabled == live_context.enabled and key == (
            live_context.thread_id,
            live_context.context_ranking,
            live_context.context_top_k,
        ):
            return live_context
        if not context.enabled:
            return context
        if key in context_overrides:
            context_overrides.move_to_end(key)
            return context_overrides[key]
        context_overrides[key] = context
        if len(context_overrides) > 8:
            _, expired = context_overrides.popitem(last=False)
            await run_in_threadpool(expired.close)
        return context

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
    def health():
        return {
            "status": "ok",
            "local_only": not pipeline.options.allow_cloud
            and not _cloud_asr(pipeline.options, pipeline.asr),
            "engines": asdict(pipeline.options),
            "busy": gate.locked(),
            "asr_residency": worker.residency,
            "context_metadata": live_context.metadata,
        }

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
    ):
        if output not in {"plain", "annotated", "json"}:
            raise HTTPException(422, "output must be plain, annotated, or json")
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
                context = await request_context(
                    follow_t3, t3_thread, context_ranking, context_top_k
                )
                kwargs = {}
                metadata = None
                if context.enabled:
                    bundle, metadata = await run_in_threadpool(
                        context.prepare,
                        pipeline,
                        repo=repo,
                        markdown=markdown,
                        chat=chat,
                        refresh=refresh_context,
                        prepare_context=lambda **inputs: worker.call("prepare_context", **inputs),
                    )
                    kwargs["ctx"] = bundle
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
                return JSONResponse(
                    t3_result_payload(result, metadata) if metadata else result.to_dict()
                )
            headers = {}
            if metadata:
                # No raw IDs in headers: collectors may use arbitrary Unicode thread IDs.
                headers["X-ContextVoice-T3-Selection"] = metadata["selection"]
            return PlainTextResponse(result.format(output), headers=headers)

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
        if gate.locked():
            raise HTTPException(409, "Transcription busy; retry after the current recording")
        async with gate:
            try:
                context = await request_context(
                    follow_t3, t3_thread, context_ranking, context_top_k
                )
                if context.enabled:
                    bundle, metadata = await run_in_threadpool(
                        context.prepare,
                        pipeline,
                        repo=repo,
                        markdown=markdown,
                        chat=chat,
                        refresh=True,
                        prepare_context=lambda **inputs: worker.call("prepare_context", **inputs),
                    )
                    return {
                        "status": "refresh",
                        "terms": len(bundle.terms),
                        "context_metadata": metadata,
                    }
                bundle, status = await worker.acall(
                    "prepare_context",
                    repo=repo,
                    markdown=markdown,
                    chat=chat,
                    refresh=True,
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
