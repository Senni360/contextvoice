"""Run inside an isolated installation: fake ASR, real in-process HTTP, no inference."""

from __future__ import annotations

import argparse
import io
import json
import os
import socket
import sys
from importlib import metadata
from pathlib import Path
from types import ModuleType


def probe(expected_root: Path, *, require_assets: bool) -> dict:
    empty_env = Path(os.environ["CONTEXTVOICE_ENV"]).resolve()

    def forbid_external_access(event, arguments):
        if event == "socket.connect":
            # Windows asyncio implements its internal wake-up socketpair with a
            # loopback connect. Permit only that stdlib call site, not API traffic.
            socketpair = getattr(socket, "_fallback_socketpair", None)
            internal_pair = (
                socketpair is not None and sys._getframe(1).f_code is socketpair.__code__
            )
            assert internal_pair and arguments[1][0] in {"127.0.0.1", "::1"}, (
                "Release probe must remain offline"
            )
        if event == "open" and isinstance(arguments[0], (str, bytes)):
            path = Path(os.fsdecode(arguments[0]))
            if path.name.startswith(".env") or path.suffix == ".env":
                assert path.resolve() == empty_env, "Unexpected environment file access"

    sys.addaudithook(forbid_external_access)
    import contextvoice
    from contextvoice import cli, doctor

    root = expected_root.resolve()
    module_files = {
        name: str(Path(module.__file__).resolve())
        for name, module in (("package", contextvoice), ("cli", cli), ("doctor", doctor))
    }
    assert all(Path(path).is_relative_to(root) for path in module_files.values()), module_files
    dist = metadata.distribution("contextvoice")
    entry = next(entry for entry in dist.entry_points if entry.name == "contextvoice")
    assert entry.value == "contextvoice.cli:app" and entry.load() is cli.app
    before = set(sys.modules)
    report = doctor.collect_report(runtime=False)
    assert report["mode"] == "METADATA_ONLY"
    assert report["torch"]["status"] == report["onnxruntime"]["status"] == "NOT_TESTED"
    assert not {"torch", "onnxruntime", "contextvoice.config"} & (set(sys.modules) - before)

    import numpy as np
    import soundfile as sf
    from fastapi.testclient import TestClient

    from contextvoice.app import server
    from contextvoice.app.pipeline import PipelineOptions
    from contextvoice.decoder.whisper_adapter import WhisperLogitsAdapter
    from contextvoice.types import Transcript

    assert Path(server.__file__).resolve().is_relative_to(root)
    adapter = WhisperLogitsAdapter(device="cpu")
    assert adapter._model is None and "whisper" not in sys.modules
    calls = {"loads": 0, "transcribe": 0}

    class Engine:
        name = "release-audit-fake"

        def __init__(self):
            calls["loads"] += 1

        def transcribe(self, audio, ctx=None):
            calls["transcribe"] += 1
            return Transcript("offline release audit", engine=self.name)

    fake = ModuleType("release_audit_fake_asr")
    fake.Engine = Engine
    sys.modules[fake.__name__] = fake
    options = PipelineOptions(asr=f"{fake.__name__}:Engine", device="cpu", fusion="none")
    console = server._console_directory()
    if require_assets:
        assert console is not None and console.resolve().is_relative_to(root)
    app = server.create_app(options=options)
    app.state.pipeline.use_gpu_lock = False
    checked = 0
    observed_csp = None
    with TestClient(app, base_url="http://localhost:8765") as client:
        assert client.get("/health").status_code == 200
        assert client.get("/docs").status_code == client.get("/redoc").status_code == 404
        schema = client.get("/openapi.json")
        assert schema.status_code == 200 and "/transcribe" in schema.json()["paths"]
        assert calls == {"loads": 0, "transcribe": 0}
        if require_assets:
            assert client.get("/console", follow_redirects=False).status_code == 307
            response = client.get("/console/")
            assert response.status_code == 200
            assert response.content == (console / "index.html").read_bytes()
            assert response.headers["x-frame-options"] == "DENY"
            assert response.headers["x-content-type-options"] == "nosniff"
            csp = response.headers["content-security-policy"]
            observed_csp = csp
            assert "default-src 'self'" in csp and "connect-src 'self'" in csp
            assert "unsafe-inline" not in csp and "frame-ancestors 'none'" in csp
            for asset in sorted(console.rglob("*")):
                if asset.is_file():
                    response = client.get("/console/" + asset.relative_to(console).as_posix())
                    assert response.status_code == 200 and response.content == asset.read_bytes()
                    checked += 1
            assert client.get("/console/%2e%2e/config.py").status_code == 404
            assert client.get("/console/.env").status_code == 404
        origins = [
            "null",
            "https://evil.example",
            "http://127.0.0.1:8765",
            "http://localhost:8766",
            "http://localhost:8765/",
            "http://localhost.evil:8765",
            "http://127.1:8765",
            "http://localhost:8765?",
            "http://localhost:8765#",
        ]
        for origin in origins:
            assert client.get("/health", headers={"Origin": origin}).status_code == 403
        assert client.get("/health", headers={"Origin": "http://localhost:8765"}).status_code == 200
        assert (
            client.get("/health", headers=[("Origin", "http://localhost:8765")] * 2).status_code
            == 403
        )
        assert (
            client.get(
                "/health", headers={"Origin": "http://localhost:8765", "Host": "localhost:8765/"}
            ).status_code
            == 403
        )
        assert client.post("/context/refresh").status_code == 200
        assert calls == {"loads": 0, "transcribe": 0}
        audio = io.BytesIO()
        sf.write(audio, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
        result = client.post(
            "/transcribe",
            content=audio.getvalue(),
            headers={"Origin": "http://localhost:8765", "Content-Type": "audio/wav"},
        )
        assert result.status_code == 200 and result.json()["text"] == "offline release audit"
        assert "access-control-allow-origin" not in result.headers
    assert calls == {"loads": 1, "transcribe": 1}
    app = server.create_app(options=options, token="offline-audit-token")
    app.state.pipeline.use_gpu_lock = False
    with TestClient(app, base_url="http://localhost:8765") as client:
        path = "/console/" if require_assets else "/health"
        assert client.get(path).status_code == 401
        assert client.get(path, headers={"Origin": "http://localhost:8765"}).status_code == 401
        headers = {"Authorization": "Bearer offline-audit-token"}
        assert client.get(path, headers=headers).status_code == 200
        assert client.get(path, headers={**headers, "Origin": "null"}).status_code == 403
    assert calls == {"loads": 1, "transcribe": 1}
    assert not {
        "torch",
        "onnxruntime",
        "whisper",
        "faster_whisper",
        "sounddevice",
        "pynput",
        "contextvoice.llm",
    } & set(sys.modules)
    loaded = {
        name: str(Path(module.__file__).resolve())
        for name, module in sys.modules.items()
        if name.startswith("contextvoice") and getattr(module, "__file__", None)
    }
    assert all(Path(path).is_relative_to(root) for path in loaded.values())
    return {
        "passed": True,
        "version": dist.version,
        "modules": module_files,
        "console_directory": str(console) if console else None,
        "served_assets": checked,
        "fake_asr": calls,
        "rejected_origin_cases": len(origins),
        "doctor": "METADATA_ONLY",
        "inference": "FAKE_ONLY",
        "gpu": "NOT_TESTED",
        "loaded_contextvoice_modules": len(loaded),
        "python": sys.version.split()[0],
        "offline_connect_guard": True,
        "interactive_docs": "DISABLED",
        "openapi": "PASS",
        "research_entrypoint": "LAZY_IMPORT_ONLY",
        "console_csp": observed_csp,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-root", type=Path, required=True)
    parser.add_argument("--allow-no-ui", action="store_true")
    args = parser.parse_args()
    print(json.dumps(probe(args.expected_root, require_assets=not args.allow_no_ui), indent=2))
