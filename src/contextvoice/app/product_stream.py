"""Loopback streaming routes. One active recording, frozen prior context.

An invalidated native ASR call retains ownership until its worker drains.
Audio and text remain in memory; diagnostics never contain provider inputs.
"""
from __future__ import annotations

import asyncio
import json
import secrets
import time
from dataclasses import replace

import numpy as np

from .pipeline import (
    PipelineResult,
    Transcript,
    apply_review_veto,
    create_pipeline,
    normalize_audio,
    plain_rich,
    read_audio,
)


class StreamManager:
    def __init__(self, pipeline, gate, max_seconds, worker):
        self.pipeline, self.gate, self.max_seconds = pipeline, gate, max_seconds
        self.worker = worker
        self.current = None

    @property
    def enabled(self):
        return self.pipeline.options.incremental_asr

    async def reap(self):
        if self.current is not None and self.current["session"].wait_closed(0):
            if self.current["correction"] is not None:
                self.current["correction"].resolver.close()
            if self.current["owner"] is not None:
                self.current["owner"].close()
            self.current = None
            if self.gate.locked():
                self.gate.release()

    async def start(self, ctx, scope):
        from .streaming import IncrementalCorrectionAdapter, StreamingConfig, StreamingSession
        await self.reap()
        if not self.enabled:
            raise ValueError("Incremental ASR is disabled")
        if self.gate.locked():
            raise LookupError("Transcription busy")
        await self.gate.acquire()
        owner = None
        resolver = None
        session = None
        try:
            options = self.pipeline.options
            if options.keep_model_loaded:
                worker = self.worker
                class WarmASR:
                    def transcribe(self, audio, ctx=None):
                        return worker.call("stream_raw", audio, ctx)
                engine = WarmASR()
            else:
                owner = create_pipeline(replace(options, resolver="none", proposal_gate="none", fusion="none",
                                                output_mode="plain", incremental_asr=False, keep_model_loaded=False))
                engine = owner.asr
            memory = self.pipeline.personal_memory()
            if memory is not None:
                from contextvoice.types import ContextBundle
                ctx = ContextBundle([*ctx.terms, *memory.terms(context=scope)], list(ctx.snippets), ctx.summary)
            correction = None
            proposals = []
            if options.resolver == "incremental":
                from contextvoice.resolve.incremental import IncrementalConfig, IncrementalResolver
                from contextvoice.resolve.proposal_gate import GateConfig, gate

                def verify(raw, proposed, context):
                    offset = len(correction.last_result.heard) if correction.last_result is not None else 0
                    cfg = GateConfig(language={"en": "en-us", "nl": "nl"}.get(options.asr_language, "auto"))
                    result = gate(raw, proposed, context, config=cfg)
                    apply_review_veto(result, memory, scope)
                    for row in result.to_dict()["decisions"]:
                        row["span"]["start"] += offset
                        row["span"]["end"] += offset
                        proposals.append(row)
                    return result

                resolver = IncrementalResolver(ctx, allow_cloud=options.allow_cloud,
                                               config=IncrementalConfig(model=options.model, tag="app-incremental", budget_usd=2),
                                               gate_fn=verify if options.proposal_gate != "none" else None)
                correction = IncrementalCorrectionAdapter(resolver)
            session = StreamingSession(engine, ctx if options.asr_hints else None, correction,
                                       StreamingConfig(max_audio_s=self.max_seconds, idle_timeout_s=30))
            self.current = {"id": secrets.token_urlsafe(24), "session": session, "owner": owner,
                            "context": ctx, "scope": scope, "correction": correction, "proposals": proposals,
                            "next_sequence": 0}
            return self.current["id"]
        except Exception:
            if session is not None:
                session.cancel()
                if not await asyncio.to_thread(session.wait_closed, 15):
                    # Hold the gate and references until the native worker drains.
                    self.current = {"id": "", "session": session, "owner": owner, "correction": correction}
                    raise
            if resolver is not None:
                resolver.close()
            if owner is not None:
                owner.close()
            self.gate.release()
            raise

    def selected(self, identifier):
        if self.current is None or not secrets.compare_digest(self.current["id"], identifier):
            raise LookupError("Stream unavailable")
        return self.current

    async def close(self):
        if self.current is not None:
            self.current["session"].cancel()
            await asyncio.to_thread(self.current["session"].wait_closed, 15)
            await self.reap()


def install_stream_routes(app, manager, *, worker, sessions, reviews, prepared, max_bytes):
    from fastapi import HTTPException, Request

    async def start(request: Request):
        if not manager.enabled:
            raise HTTPException(409, "Start the server with --incremental-asr")
        try:
            body = bytearray()
            async for chunk in request.stream():
                if len(body) + len(chunk) > 4096:
                    raise ValueError()
                body.extend(chunk)
            payload = json.loads(body)
            if not isinstance(payload, dict) or set(payload) - {"repo", "context_session", "t3_thread", "follow_t3"}:
                raise ValueError()
            if "repo" in payload and (not isinstance(payload["repo"], str) or len(payload["repo"]) > 2048):
                raise ValueError()
            if "follow_t3" in payload and type(payload["follow_t3"]) is not bool:
                raise ValueError()
            scope = {}
            if payload.get("context_session"):
                if any(payload.get(k) for k in ("repo", "t3_thread", "follow_t3")) or not isinstance(payload["context_session"], str):
                    raise ValueError()
                ctx, metadata = sessions.get(payload["context_session"])
                if metadata.get("project_path"):
                    scope["repo"] = metadata["project_path"]
                if metadata.get("thread_id"):
                    scope["thread"] = metadata["thread_id"]
            else:
                if manager.gate.locked():
                    raise LookupError()
                repo = payload.get("repo") or None
                key = prepared.key(repo=repo, thread=payload.get("t3_thread"), follow=payload.get("follow_t3"))
                if key is not None:
                    ctx, metadata = prepared.consume(key)
                    if metadata.get("thread_id"):
                        scope["thread"] = metadata["thread_id"]
                    if metadata.get("project_path"):
                        scope["repo"] = metadata["project_path"]
                else:
                    ctx, _ = await worker.acall("prepare_context", repo=repo)
                if repo:
                    scope["repo"] = repo
            identifier = await manager.start(ctx, scope)
            return {"stream_id": identifier, "sample_rate": 16000, "cloud_correction": manager.pipeline.options.resolver == "incremental"}
        except LookupError:
            raise HTTPException(409, "Transcription busy or context session expired") from None
        except (ValueError, TypeError):
            raise HTTPException(422, "Invalid streaming start request") from None
        except Exception:  # noqa: BLE001 - provider/native payloads may contain private inputs
            raise HTTPException(503, "Unable to start incremental transcription") from None

    async def push(request: Request, stream_id: str, sequence: int):
        try:
            current = manager.selected(stream_id)
            if sequence != current["next_sequence"]:
                raise ValueError()
            body = bytearray()
            async for part in request.stream():
                if len(body) + len(part) > min(max_bytes, 512000):
                    raise ValueError()
                body.extend(part)
            if request.headers.get("content-type") == "application/x-contextvoice-f32":
                if not body or len(body) % 4:
                    raise ValueError()
                samples = np.frombuffer(body, dtype="<f4").copy()
            else:
                audio, rate = read_audio(bytes(body))
                samples = normalize_audio(audio, rate)
            snapshot = current["session"].push(samples)
            current["next_sequence"] += 1
            return {"status": snapshot.state, "received_s": snapshot.received_s,
                    "committed_s": snapshot.committed_s, "next_sequence": current["next_sequence"],
                    "metrics": snapshot.metrics}
        except LookupError:
            raise HTTPException(409, "Stream unavailable") from None
        except Exception:  # noqa: BLE001 - provider/native payloads may contain private inputs
            raise HTTPException(422, "Invalid, out-of-order or excessive streaming audio") from None

    async def stop(stream_id: str):
        started = time.perf_counter()
        try:
            current = manager.selected(stream_id)
            final = await asyncio.to_thread(current["session"].stop, 30)
            if final.status != "complete":
                raise LookupError()
            result = PipelineResult(plain_rich(Transcript(final.raw_text)), current["context"],
                                    {"stream_stop": final.stop_latency_ms, "total": (time.perf_counter() - started) * 1000},
                                    list(final.issues), resolved=final.text, raw=final.raw_text,
                                    proposals=current["proposals"], output_mode=manager.pipeline.options.output_mode,
                                    stage_status={"asr": "batch_cloud_chunks" if manager.pipeline.options.asr == "cloud-chunks" else "local_chunked",
                                                  "stream": final.status})
            result.format("agent")
            payload = result.to_dict()
            payload["context"] = {"terms": [], "snippets": [], "summary": ""}
            payload["stream_metrics"] = final.metrics
            owner = current["owner"]
            if owner is not None:
                instance = getattr(owner.asr, "instance", None)
                metadata = getattr(instance, "last_metadata", {})
                payload["asr_metadata"] = {key: value for key, value in metadata.items()
                                           if key in {"language", "provider", "model", "word_count", "encoding_ms", "http_ms", "client_wall_ms", "timestamp_status"}}
            payload["review_result_id"] = reviews.issue(result, current["scope"])
            payload["review_memory_enabled"] = reviews.memory is not None
            return payload
        except LookupError:
            raise HTTPException(409, "Stream unavailable or failed; no text delivered") from None
        except Exception:  # noqa: BLE001 - provider/native payloads may contain private inputs
            raise HTTPException(503, "Incremental transcription failed; no text delivered") from None
        finally:
            await manager.reap()

    async def cancel(stream_id: str):
        try:
            current = manager.selected(stream_id)
            current["session"].cancel()
            await manager.reap()
            return {"status": "cancelled", "draining": manager.current is not None}
        except LookupError:
            raise HTTPException(409, "Stream unavailable") from None

    start.__annotations__["request"] = push.__annotations__["request"] = Request
    app.post("/stream/start")(start)
    app.post("/stream/{stream_id}/audio")(push)
    app.post("/stream/{stream_id}/stop")(stop)
    app.post("/stream/{stream_id}/cancel")(cancel)
