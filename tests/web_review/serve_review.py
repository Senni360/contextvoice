"""Real ASGI bridge + synthetic pipeline. No model, microphone, or external service."""

from __future__ import annotations

import argparse
import io
import math
import struct
import threading
import time
import wave
from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, JSONResponse, Response

from contextvoice.app.pipeline import PipelineOptions, PipelineResult
from contextvoice.app.server import create_app
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = Path("D:/contextvoice-data/runs/review-web-console")


def fixture_wav(seconds=1.0, rate=48000, channels=2):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        tone = bytearray()
        for index in range(round(seconds * rate)):
            value = round(6000 * math.sin(2 * math.pi * 440 * index / rate))
            tone.extend(struct.pack("<h", value) * channels)
        audio.writeframes(tone)
    return output.getvalue()


class SyntheticPipeline:
    """Native-thread stand-in, deliberately delayed to inspect real admission gating."""

    options = PipelineOptions(asr="review fixture / no model", fusion="none", device="cpu")

    def __init__(self):
        self.mode = {"status": 200, "delay": 0, "injection": False, "health": "ready"}
        self.requests = []
        self.started = threading.Event()
        self.finished = threading.Event()

    def transcribe(self, audio, sample_rate, **kwargs):
        self.started.set()
        self.finished.clear()
        mode = dict(self.mode)
        self.requests.append({"frames": len(audio), "rate": sample_rate, "kwargs": kwargs})
        try:
            time.sleep(min(3, max(0, float(mode["delay"]))))
            attack = '<img src=x onerror="window.__reviewInjected=true">'
            word = attack if mode["injection"] else "useState"
            rich = RichTranscript(
                spans=[
                    Span("rename", 0, 0.2, [Candidate("rename", 1)]),
                    Span(word, 0.2, 0.6, [Candidate(word, 0.9), Candidate("use state", 0.4)]),
                    Span("in App.tsx", 0.6, 1, [Candidate("in App.tsx", 1)]),
                ]
            )
            return PipelineResult(
                rich=rich,
                context=ContextBundle(),
                warnings=[attack] if mode["injection"] else [],
                stage_status={"asr": "synthetic; no inference"},
            )
        finally:
            self.finished.set()

    def prepare_context(self, **kwargs):
        self.requests.append({"refresh": kwargs})
        return ContextBundle(), "review fixture"


def build_app(*, token=None):
    pipeline = SyntheticPipeline()
    app = create_app(pipeline, token=token)
    app.state.review = pipeline

    @app.middleware("http")
    async def synthetic_faults(request, call_next):
        # Faults wrap real bridge routes only; success traverses production middleware.
        path = request.url.path
        if path == "/transcribe" and pipeline.mode["status"] != 200:
            status = int(pipeline.mode["status"])
            return JSONResponse({"detail": f"Synthetic review failure {status}"}, status)
        if path == "/health" and pipeline.mode["health"] == "401":
            return JSONResponse({"detail": "Synthetic token boundary"}, 401)
        if path == "/health" and pipeline.mode["health"] == "busy":
            data = {
                "status": "ok",
                "busy": True,
                "local_only": True,
                "engines": {"asr": "synthetic busy fixture"},
                "asr_residency": app.state.worker.residency,
            }
            return JSONResponse(data)
        return await call_next(request)

    @app.post("/__review/mode")
    async def mode(request: Request):
        supplied = await request.json()
        for key in pipeline.mode:
            if key in supplied:
                pipeline.mode[key] = supplied[key]
        return dict(pipeline.mode)

    @app.get("/__review/state")
    def state():
        return {"requests": pipeline.requests, "mode": pipeline.mode}

    @app.get("/__review/tone.wav")
    def wav():
        return Response(fixture_wav(), media_type="audio/wav")

    @app.get("/__review/checks.mjs")
    def checks():
        return FileResponse(
            Path(__file__).with_name("browser_checks.mjs"), media_type="text/javascript"
        )

    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8893)
    args = parser.parse_args()
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    uvicorn.run(build_app(), host="127.0.0.1", port=args.port, log_level="warning")
