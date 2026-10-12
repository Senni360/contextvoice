"""Independent production bridge integration, bounded cancellation, and Node checks."""

import asyncio
import shutil
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from .serve_review import build_app, fixture_wav


def test_actual_assets_and_health_are_model_free():
    app = build_app()
    with TestClient(app, base_url="http://127.0.0.1:8893") as client:
        redirect = client.get("/console", follow_redirects=False)
        assert redirect.status_code == 307
        assert redirect.headers["location"].endswith("/console/")
        for asset in (
            "",
            "console.mjs",
            "audio.mjs",
            "protocol.mjs",
            "recorder-worklet.js",
            "console.css",
        ):
            response = client.get(f"/console/{asset}")
            assert response.status_code == 200
            assert "unsafe-inline" not in response.headers["content-security-policy"]
            assert response.headers["x-content-type-options"] == "nosniff"
        health = client.get("/health").json()
        assert health["busy"] is False
        assert health["local_only"] is True
        assert health["asr_residency"] == {
            "enabled": False,
            "state": "disabled",
            "session_active": False,
            "device": None,
            "gpu_exclusive": False,
        }
        assert app.state.review.requests == []


def test_real_origin_token_and_pcm_boundary():
    app = build_app(token="offline-review-token")
    with TestClient(app, base_url="http://127.0.0.1:8893") as client:
        assert client.get("/console/").status_code == 401
        headers = {"Authorization": "Bearer offline-review-token"}
        assert client.get("/console/", headers=headers).status_code == 200
        headers.update({"Content-Type": "audio/wav", "Origin": "http://127.0.0.1:8893"})
        response = client.post(
            "/transcribe?output=json&repo=C%3A%5Creview%26fixture",
            content=fixture_wav(rate=16000, channels=1),
            headers=headers,
        )
        assert response.status_code == 200
        assert response.json()["plain"] == "rename useState in App.tsx"
        assert app.state.review.requests[-1]["frames"] == 16000
        assert app.state.review.requests[-1]["kwargs"]["repo"] == "C:\\review&fixture"
        headers["Origin"] = "null"
        assert client.post("/transcribe", content=b"x", headers=headers).status_code == 403
        headers["Origin"] = "http://localhost:8893"
        assert client.post("/transcribe", content=b"x", headers=headers).status_code == 403


@pytest.mark.parametrize("status", [401, 409, 415, 500, 503])
def test_fault_fixture_is_explicit_bounded_and_retryable(status):
    app = build_app()
    with TestClient(app, base_url="http://127.0.0.1:8893") as client:
        app.state.review.mode["status"] = status
        response = client.post("/transcribe?output=json", content=b"x")
        assert response.status_code == status
        assert len(response.content) < 100
        app.state.review.mode["status"] = 200
        response = client.post(
            "/transcribe?output=json",
            content=fixture_wav(rate=16000, channels=1),
            headers={"Content-Type": "audio/wav"},
        )
        assert response.status_code == 200


def test_repeated_asgi_cancellation_keeps_native_gate_until_drain():
    async def scenario():
        app = build_app()
        app.state.review.mode["delay"] = 0.25
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:8893"
            ) as client,
        ):
            body = fixture_wav(rate=16000, channels=1)
            headers = {"Content-Type": "audio/wav"}
            pending = asyncio.create_task(
                client.post("/transcribe?output=json", content=body, headers=headers)
            )
            try:
                async with asyncio.timeout(2):
                    while not app.state.review.started.is_set():
                        await asyncio.sleep(0.005)
                pending.cancel()
                await asyncio.sleep(0.01)
                pending.cancel()
                assert (await client.get("/health")).json()["busy"] is True
                busy = await client.post("/transcribe", content=body, headers=headers)
                assert busy.status_code == 409
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(pending, 2)
                assert app.state.review.finished.is_set()
                assert (await client.get("/health")).json()["busy"] is False
            finally:
                if not pending.done():
                    pending.cancel()
                    try:
                        await pending
                    except asyncio.CancelledError:
                        pass

    asyncio.run(scenario())


def test_independent_node_boundaries():
    node = shutil.which("node")
    assert node
    root = Path(__file__).resolve().parents[2]
    completed = subprocess.run(
        [node, "--test", str(Path(__file__).with_name("boundaries.test.mjs"))],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
