"""Loopback review fixture: production server/worker/pipeline, injected ASR only.

Run with PYTHONPATH=<this checkout>/src using the existing shared Python venv.
No model, hardware microphone, desktop delivery, or external service is used.
"""

from __future__ import annotations

import argparse
import io
import math
import socket
import struct
import threading
import time
import wave
from pathlib import Path

from fastapi import Request
from fastapi.responses import FileResponse, Response

from contextvoice.app import server
from contextvoice.app.pipeline import Pipeline, PipelineOptions
from contextvoice.types import Candidate, ContextBundle, RichTranscript, Span, Term, Transcript

ROOT = Path(__file__).resolve().parents[1]


def wav_bytes(seconds=1, rate=48000, channels=2):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        cycle = b"".join(
            struct.pack("<h", round(4000 * math.sin(2 * math.pi * 440 * i / rate))) * channels
            for i in range(rate)
        )
        audio.writeframes(cycle * seconds)
    return output.getvalue()


class Fixture:
    name = "final-console-synthetic-ASR"

    def __init__(self):
        self.delay = 0
        self.calls = []
        self.contexts = []
        self.context_started = threading.Event()
        self.context_finished = threading.Event()

    def transcribe(self, audio, ctx=None):
        self.calls.append(
            {"frames": len(audio), "dtype": str(audio.dtype), "shape": list(audio.shape)}
        )
        return Transcript("rename use state in App.tsx", engine=self.name)

    def collect(self, repo=None, markdown=None, chat=None):
        self.context_started.set()
        self.context_finished.clear()
        self.contexts.append({"repo": str(repo) if repo is not None else None})
        time.sleep(self.delay)
        self.context_finished.set()
        return ContextBundle(terms=[Term("useState")])

    def fuse(self, transcript, phones, ctx):
        return RichTranscript(
            [
                Span("rename", 0, 0.2, [Candidate("rename", 1)]),
                Span(
                    "use state",
                    0.2,
                    0.6,
                    [Candidate("useState", 0.9, "context"), Candidate("use state", 0.4, "asr")],
                ),
                Span("in App.tsx", 0.6, 1, [Candidate("in App.tsx", 1)]),
            ],
            base=transcript,
        )


def build_app():
    fixture = Fixture()
    pipeline = Pipeline(
        fixture,
        collector=fixture.collect,
        fusion=fixture.fuse,
        options=PipelineOptions(asr=fixture.name, fusion="none", device="cpu"),
        use_gpu_lock=False,
        auto_context=False,
    )
    app = server.create_app(pipeline)
    app.state.fixture = fixture
    app.state.observed = []

    @app.middleware("http")
    async def observe(request: Request, call_next):
        response = await call_next(request)
        app.state.observed.append(
            {
                "path": request.url.path,
                "query": request.url.query,
                "method": request.method,
                "status": response.status_code,
                "content_type": request.headers.get("content-type"),
            }
        )
        return response

    @app.get("/__final/state")
    def state():
        return {
            "asr": fixture.calls,
            "contexts": fixture.contexts,
            "requests": app.state.observed,
            "context_started": fixture.context_started.is_set(),
            "context_finished": fixture.context_finished.is_set(),
            "server_import": str(Path(server.__file__).resolve()),
            "assets": str(server._console_directory().resolve()),
        }

    @app.post("/__final/mode")
    async def mode(request: Request):
        fixture.delay = min(2, max(0, float((await request.json()).get("delay", 0))))
        fixture.context_started.clear()
        fixture.context_finished.clear()
        return {"delay": fixture.delay}

    @app.get("/__final/audio/{seconds}")
    def audio(seconds: int):
        if seconds not in (1, 60, 61):
            return Response(status_code=404)
        return Response(wav_bytes(seconds), media_type="audio/wav")

    @app.get("/__final/checks.mjs")
    def checks():
        return FileResponse(
            ROOT / "tests/final_console_check/checks.mjs", media_type="text/javascript"
        )

    return app


def deny_outbound():
    original = socket.socket.connect

    def connect(sock, address):
        # asyncio on Windows may implement socketpair using loopback TCP.
        import sys

        caller = sys._getframe(1)
        if (
            caller.f_code.co_filename == socket.__file__
            and caller.f_code.co_name == "_fallback_socketpair"
        ):
            return original(sock, address)
        raise AssertionError("Final console fixture forbids outbound connections")

    socket.socket.connect = connect
    socket.socket.connect_ex = lambda *args: (_ for _ in ()).throw(
        AssertionError("Outbound connect_ex")
    )


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18935)
    args = parser.parse_args()
    deny_outbound()
    print(f"Fixture from {ROOT}; http://127.0.0.1:{args.port}/console/", flush=True)
    uvicorn.run(build_app(), host="127.0.0.1", port=args.port, log_level="warning")
