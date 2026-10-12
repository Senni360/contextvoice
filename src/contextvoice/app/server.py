"""Loopback HTTP API. Raw audio bodies avoid multipart and temporary recording files."""

import asyncio
import io
import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import Annotated, Any

from .pipeline import (
    CloudNotAllowed,
    ComponentUnavailable,
    Pipeline,
    PipelineError,
    PipelineOptions,
    create_pipeline,
    read_audio,
)
from .worker import PipelineWorker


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
    except ImportError as exc:
        raise ComponentUnavailable("Server requires fastapi and uvicorn.") from exc
    if max_audio_bytes <= 0 or max_duration_seconds <= 0:
        raise ValueError("Audio limits must be positive")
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

    app = FastAPI(title="ContextVoice local API", version="0.1.0", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.worker = worker

    @app.middleware("http")
    async def local_access(request: Request, call_next):
        # Block drive-by browser submissions; CLI/native clients do not send Origin.
        if request.headers.get("origin"):
            return JSONResponse(
                {"detail": "Browser-origin requests are disabled."}, status_code=403
            )
        if token:
            supplied = request.headers.get("authorization", "")
            if not secrets.compare_digest(supplied, f"Bearer {token}"):
                return JSONResponse({"detail": "Bearer token required."}, status_code=401)
        return await call_next(request)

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
    return app
