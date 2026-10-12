"""Manual T3 preview fixture: real bridge + read-only UI, fake pipeline, loopback only.

Run with --ui-root pointing at the owner's web directory. No microphone, clipboard,
model, collector, or LLM is used. JSON evidence is written only beneath D:.
"""

import argparse
import asyncio
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

from contextvoice.app import server
from contextvoice.app.pipeline import PipelineOptions

PAYLOAD = '<img src="/review-xss" onerror="window.reviewXSS=1"><svg onload="window.reviewXSS=2">'


class Pipeline:
    def __init__(self):
        self.options = PipelineOptions(asr=PAYLOAD, device="cpu", fusion="none")
        self.transcriptions = 0
        self.collections = 0

    def prepare_context(self, **kwargs):
        self.collections += 1
        return SimpleNamespace(terms=[]), PAYLOAD

    def transcribe(self, *args, **kwargs):
        self.transcriptions += 1
        result = {
            "text": PAYLOAD,
            "plain": PAYLOAD,
            "annotated": PAYLOAD,
            "resolved": PAYLOAD,
            "rich": {
                "spans": [
                    {
                        "heard": PAYLOAD,
                        "start": 0,
                        "end": 0.1,
                        "candidates": [
                            {"text": PAYLOAD, "score": 1, "source": PAYLOAD},
                            {"text": PAYLOAD + " alternative", "score": 0.5, "source": PAYLOAD},
                        ],
                    }
                ]
            },
            "warnings": [PAYLOAD],
            "stage_status": {PAYLOAD: PAYLOAD},
            "context": {"terms": []},
            "timings_ms": {"total": 1},
        }
        return SimpleNamespace(to_dict=lambda: result)


def deny_outbound():
    original = socket.socket.connect

    def connect(sock, address):
        caller = sys._getframe(1)
        if (
            caller.f_code.co_filename == socket.__file__
            and caller.f_code.co_name == "_fallback_socketpair"
        ):
            return original(sock, address)
        raise AssertionError("Browser fixture attempted an outbound connection")

    socket.socket.connect = connect
    socket.socket.connect_ex = lambda *args: (_ for _ in ()).throw(
        AssertionError("Outbound connect_ex")
    )
    from contextvoice import llm

    llm.chat = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("LLM access"))


async def run(ui_root, evidence):
    server._console_directory = lambda: ui_root
    pipeline = Pipeline()
    app = server.create_app(pipeline)
    token_app = server.create_app(Pipeline(), token="review-only-token")
    requests = []

    def save():
        evidence.write_text(
            json.dumps(
                {
                    "requests": requests,
                    "transcriptions": pipeline.transcriptions,
                    "collections": pipeline.collections,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    async def observed(scope, receive, send):
        if scope["type"] != "http":
            return await app(scope, receive, send)
        entry = {
            "path": scope["path"],
            "query": scope["query_string"].decode(),
            "method": scope["method"],
            "scheme": scope["scheme"],
            "origin": dict(scope["headers"]).get(b"origin", b"").decode(),
        }

        async def recorded(message):
            if message["type"] == "http.response.start":
                entry["status"] = message["status"]
                entry["headers"] = {k.decode(): v.decode() for k, v in message["headers"]}
            await send(message)

        try:
            await app(scope, receive, recorded)
        finally:
            requests.append(entry)
            save()

    attacker = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @attacker.get("/")
    def attacker_page():
        return HTMLResponse(
            "<!doctype html><title>Offline foreign origin fixture</title><p>Controlled loopback attacker fixture.</p>"
        )

    @attacker.get("/evidence")
    def get_evidence():
        return JSONResponse(
            {
                "requests": requests,
                "transcriptions": pipeline.transcriptions,
                "collections": pipeline.collections,
            }
        )

    configs = [
        uvicorn.Config(application, host="127.0.0.1", port=port, log_level="warning")
        for application, port in ((observed, 18865), (attacker, 18866), (token_app, 18867))
    ]
    await asyncio.gather(*(uvicorn.Server(config).serve() for config in configs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ui-root", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    arguments = parser.parse_args()
    if not arguments.ui_root.joinpath("index.html").is_file():
        parser.error("UI owner has not supplied index.html")
    if arguments.evidence.resolve().drive.upper() != "D:":
        parser.error("Evidence must stay on D:")
    deny_outbound()
    asyncio.run(run(arguments.ui_root.resolve(), arguments.evidence))
