"""Loopback-only standalone UI fixtures. Never import the app, a model, or GPU code."""

from __future__ import annotations

import argparse
import io
import json
import math
import mimetypes
import struct
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path("D:/contextvoice-data/runs/web-console")
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
)
MODE = {"health": "ready", "transcribe": "success", "delay": 0.0}
REQUESTS: list[dict] = []
LOCK = threading.Lock()
BUSY = False


def fixture_wav() -> bytes:
    """One second, stereo 48 kHz, 440 Hz; no real microphone data."""
    out = io.BytesIO()
    with wave.open(out, "wb") as recording:
        recording.setnchannels(2)
        recording.setsampwidth(2)
        recording.setframerate(48_000)
        frames = bytearray()
        for i in range(48_000):
            value = round(math.sin(2 * math.pi * 440 * i / 48_000) * 12_000)
            frames.extend(struct.pack("<hh", value, value // 2))
        recording.writeframes(frames)
    return out.getvalue()


RESULT = {
    "schema_version": 1,
    "plain": "rename useState in AuthProvider.tsx",
    "text": "rename useState in AuthProvider.tsx",
    "annotated": 'rename [[heard "use state" | useState 0.91 | use state 0.40]] in AuthProvider.tsx',
    "resolved": None,
    "rich": {
        "spans": [
            {"heard": "rename", "start": 0.0, "end": 0.2, "candidates": []},
            {
                "heard": "use state",
                "start": 0.2,
                "end": 0.6,
                "candidates": [
                    {"text": "useState", "score": 0.91, "source": "context"},
                    {"text": "use state", "score": 0.40, "source": "asr"},
                ],
            },
            {"heard": "in AuthProvider.tsx", "start": 0.6, "end": 1.0, "candidates": []},
        ],
    },
    "context": {"terms": [{"text": "useState"}, {"text": "AuthProvider.tsx"}]},
    "timings_ms": {"total": 1284.0},
    "stage_status": {"context": "mock fixture", "asr_hints": "disabled"},
    "warnings": ["Mock API fixture. No speech model, GPU, or real microphone was used."],
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, _format, *_args):
        pass  # Do not print request query parameters or bodies.

    def respond(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            pass

    def send_json(self, data: dict, status: int = 200):
        self.respond(status, json.dumps(data).encode(), "application/json")

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/health":
            if MODE["health"] == "401":
                self.send_json({"detail": "Bearer token required."}, 401)
            elif MODE["health"] == "invalid":
                self.send_json({"status": "wrong"})
            else:
                self.send_json(
                    {
                        "status": "ok",
                        "busy": BUSY or MODE["health"] == "busy",
                        "local_only": None if MODE["health"] == "unknown" else MODE["health"] != "cloud",
                        "engines": {
                            "asr": "MOCK / no model",
                            "phonetic": "none",
                            "fusion": "auto",
                            "decoder": "none",
                            "resolver": "none",
                            "device": "cpu",
                            "asr_hints": False,
                            "fusion_mode": "conservative",
                            "keep_model_loaded": False,
                        },
                        "asr_residency": {
                            "enabled": False,
                            "state": "disabled",
                            "session_active": False,
                            "device": None,
                            "gpu_exclusive": False,
                        },
                    }
                )
            return
        if path == "/__mock/state":
            self.send_json({"mode": MODE, "requests": REQUESTS, "busy": BUSY})
            return
        if path == "/fixture.wav":
            self.respond(200, fixture_wav(), "audio/wav")
            return
        if path == "/fixture.flac" and (ARTIFACTS / "synthetic.flac").is_file():
            self.respond(200, (ARTIFACTS / "synthetic.flac").read_bytes(), "audio/flac")
            return
        if path == "/checks.mjs":
            self.respond(
                200, (ROOT / "tests/web/browser-checks.mjs").read_bytes(), "text/javascript"
            )
            return
        if path == "/console":
            self.send_response(302)
            self.send_header("Location", "/console/")
            self.end_headers()
            return
        if path.startswith("/console/"):
            relative = path.removeprefix("/console/") or "index.html"
            target = (ROOT / "web" / relative).resolve()
            if not target.is_relative_to((ROOT / "web").resolve()) or not target.is_file():
                self.send_json({"detail": "Not found"}, 404)
                return
            content_type = (
                "text/javascript"
                if target.suffix in {".mjs", ".js"}
                else mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            )
            self.respond(200, target.read_bytes(), content_type)
            return
        self.send_json({"detail": "Mock route not found"}, 404)

    def do_POST(self):
        global BUSY
        parsed = urlsplit(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        if length > 4 * 1024 * 1024:
            self.send_json({"detail": "Mock body too large"}, 413)
            return
        body = self.rfile.read(length)
        if parsed.path == "/__mock/mode":
            supplied = json.loads(body)
            MODE.update({key: value for key, value in supplied.items() if key in MODE})
            self.send_json({"mode": MODE})
            return
        if parsed.path == "/context/refresh":
            REQUESTS.append({"path": parsed.path, "query": parse_qs(parsed.query), "bytes": length})
            self.send_json({"status": "refreshed", "terms": 2})
            return
        if parsed.path != "/transcribe":
            self.send_json({"detail": "Mock route not found"}, 404)
            return
        with LOCK:
            if BUSY:
                self.send_json(
                    {"detail": "Transcription busy; retry after the current recording"}, 409
                )
                return
            BUSY = True
        try:
            time.sleep(min(5, max(0, float(MODE["delay"]))))
            if MODE["transcribe"] in {"409", "422", "503"}:
                status = int(MODE["transcribe"])
                self.send_json(
                    {
                        "detail": {
                            409: "Transcription busy",
                            422: "Recording exceeds the configured duration limit",
                            503: "Required audio dependency is unavailable",
                        }[status]
                    },
                    status,
                )
                return
            if self.headers.get("Content-Type") != "audio/wav" or parse_qs(parsed.query).get(
                "output"
            ) != ["json"]:
                self.send_json({"detail": "Expected raw audio/wav bytes and output=json"}, 400)
                return
            try:
                with wave.open(io.BytesIO(body)) as recording:
                    info = {
                        "rate": recording.getframerate(),
                        "channels": recording.getnchannels(),
                        "width": recording.getsampwidth(),
                        "frames": recording.getnframes(),
                    }
            except (wave.Error, EOFError):
                self.send_json({"detail": "Invalid WAV"}, 422)
                return
            if (
                info["rate"] != 16000
                or info["channels"] != 1
                or info["width"] != 2
                or not 0 < info["frames"] <= 960000
            ):
                self.send_json({"detail": "Expected mono 16kHz PCM16 within sixty seconds"}, 422)
                return
            REQUESTS.append(
                {
                    "path": parsed.path,
                    "query": parse_qs(parsed.query),
                    "content_type": self.headers.get("Content-Type"),
                    "bytes": length,
                    "audio": info,
                }
            )
            result = json.loads(json.dumps(RESULT))
            if MODE["transcribe"] == "injection":
                attack = '<img src=x onerror="window.__injected=true">'
                result["rich"]["spans"][1]["heard"] = attack
                result["rich"]["spans"][1]["candidates"][1]["text"] = attack
                result["plain"] = attack
                result["annotated"] = attack
                result["warnings"] = [attack]
            elif MODE["transcribe"] == "empty":
                result.update(plain="", annotated="", rich={"spans": []})
            elif MODE["transcribe"] == "resolved":
                result["resolved"] = "Rename useState in AuthProvider.tsx."
            elif MODE["transcribe"] == "review":
                result.update(
                    plain="Ask Claude about useState.",
                    annotated='Ask [[heard "cloud" | Claude 0.80 | cloud 0.40]] about useState.',
                    resolved="Ask Claude about useState.",
                    rich={"spans": [
                        {"heard": "Ask", "candidates": []},
                        {"heard": "cloud", "candidates": [
                            {"text": "Claude", "score": 0.8, "source": "context"},
                            {"text": "cloud", "score": 0.4, "source": "asr"},
                            {"text": "Claud", "score": 0.3, "source": "context"},
                            {"text": "Claude", "score": 0.2, "source": "context"},
                        ]},
                        {"heard": "about", "candidates": []},
                        {"heard": "use state.", "candidates": [{"text": "useState.", "score": 0.9, "source": "context"}]},
                    ]},
                )
            self.send_json(result)
        finally:
            BUSY = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--write-fixtures", action="store_true")
    args = parser.parse_args()
    if args.write_fixtures:
        # Optional existing audio dependency; no inference, installs, or network.
        import soundfile as sf

        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        samples, rate = sf.read(io.BytesIO(fixture_wav()))
        sf.write(ARTIFACTS / "synthetic.flac", samples, rate, format="FLAC", subtype="PCM_16")
    print(f"MOCK ONLY: http://127.0.0.1:{args.port}/console/", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
