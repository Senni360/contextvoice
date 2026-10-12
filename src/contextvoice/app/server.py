"""Loopback HTTP API. Raw audio bodies avoid multipart and temporary recording files."""

import asyncio
import io
import re
import secrets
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
    owned = pipeline is None
    pipeline = pipeline or create_pipeline(options)
    gate = asyncio.Lock()
    worker = PipelineWorker(pipeline, close_pipeline=owned)

    @asynccontextmanager
    async def lifespan(app: Any):
        try:
            yield
        finally:
            await run_in_threadpool(worker.close)

    app = FastAPI(
        title="ContextVoice local API",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
    )
    app.state.pipeline = pipeline
    app.state.worker = worker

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
            "local_only": not pipeline.options.allow_cloud,
            "engines": asdict(pipeline.options),
            "busy": gate.locked(),
            "asr_residency": worker.residency,
        }

    async def transcribe(
        request: Request,
        repo: str | None = None,
        markdown: Annotated[list[str] | None, Query()] = None,
        chat: str | None = None,
        output: str = "json",
        refresh_context: bool = False,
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
                result = await worker.acall(
                    "transcribe",
                    audio,
                    sample_rate,
                    repo=repo,
                    markdown=markdown,
                    chat=chat,
                    refresh_context=refresh_context,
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
                return JSONResponse(result.to_dict())
            return PlainTextResponse(result.format(output))

    app.post("/transcribe")(transcribe)

    async def refresh_context(
        repo: str | None = None,
        markdown: Annotated[list[str] | None, Query()] = None,
        chat: str | None = None,
    ):
        if gate.locked():
            raise HTTPException(409, "Transcription busy; retry after the current recording")
        async with gate:
            try:
                bundle, status = await worker.acall(
                    "prepare_context",
                    repo=repo,
                    markdown=markdown,
                    chat=chat,
                    refresh=True,
                )
            except Exception:  # noqa: BLE001 - do not expose collector context or payloads
                raise HTTPException(500, "Context refresh failed") from None
        return {"status": status, "terms": len(bundle.terms)}

    app.post("/context/refresh")(refresh_context)
    console = _console_directory()
    if console is not None:
        app.mount("/console", StaticFiles(directory=console, html=True), name="console")
    return app
