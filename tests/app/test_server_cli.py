from __future__ import annotations

import asyncio
import json
import threading

import httpx
from fastapi.testclient import TestClient

from contextvoice.app.pipeline import ComponentUnavailable
from contextvoice.app.server import create_app
from contextvoice.cli import app


def test_http_offline_e2e_all_outputs(pipeline, wav_bytes, asr):
    with TestClient(create_app(pipeline)) as client:
        assert client.get("/health").json()["local_only"] is True
        response = client.post(
            "/transcribe", content=wav_bytes, headers={"Content-Type": "audio/wav"}
        )
        assert response.status_code == 200
        assert response.json()["text"] == "rename use state"
        assert response.json()["rich"]["base"]["engine"] == "offline-test"
        for output in ("plain", "annotated"):
            response = client.post(
                f"/transcribe?output={output}",
                content=wav_bytes,
                headers={"Content-Type": "application/octet-stream"},
            )
            assert response.status_code == 200
            assert response.text == "rename use state"
    assert len(asr.calls) == 3


def test_http_context_query_parameters(pipeline, wav_bytes):
    from contextvoice.types import ContextBundle

    seen = []
    pipeline.collector = lambda repo, markdown, chat: (
        seen.append((repo, markdown, chat)) or ContextBundle()
    )
    with TestClient(create_app(pipeline)) as client:
        response = client.post(
            "/transcribe?repo=x&markdown=a.md&markdown=b.md&chat=chat.json",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav"},
        )
    assert response.status_code == 200
    assert seen == [("x", ["a.md", "b.md"], "chat.json")]


def test_http_validation_and_limits(pipeline, wav_bytes, asr):
    with TestClient(create_app(pipeline, max_audio_bytes=len(wav_bytes))) as client:
        assert client.post("/transcribe", content=b"bad").status_code == 415
        headers = {"Content-Type": "audio/wav"}
        assert client.post("/transcribe", content=b"", headers=headers).status_code == 422
        assert client.post("/transcribe", content=b"bad", headers=headers).status_code == 422
        assert (
            client.post("/transcribe", content=wav_bytes + b"extra", headers=headers).status_code
            == 413
        )
        assert (
            client.post(
                "/transcribe?output=invalid", content=wav_bytes, headers=headers
            ).status_code
            == 422
        )
    assert not asr.calls


def test_duration_limit_checked_before_engine(pipeline, wav_bytes, asr):
    with TestClient(create_app(pipeline, max_duration_seconds=0.01)) as client:
        response = client.post(
            "/transcribe", content=wav_bytes, headers={"Content-Type": "audio/wav"}
        )
        assert response.status_code == 422
    assert not asr.calls


def test_browser_origin_blocked_and_token_checked(pipeline, wav_bytes):
    with TestClient(create_app(pipeline, token="offline-secret")) as client:
        assert client.get("/health").status_code == 401
        assert (
            client.get("/health", headers={"Authorization": "Bearer offline-secret"}).status_code
            == 200
        )
        response = client.post(
            "/transcribe",
            content=wav_bytes,
            headers={
                "Content-Type": "audio/wav",
                "Origin": "https://untrusted.example",
                "Authorization": "Bearer offline-secret",
            },
        )
        assert response.status_code == 403


def test_missing_component_503_and_unexpected_errors_not_echoed(pipeline, wav_bytes):
    def missing(*args):
        raise ComponentUnavailable("ASR not merged")

    pipeline.asr.transcribe = missing
    with TestClient(create_app(pipeline)) as client:
        headers = {"Content-Type": "audio/wav"}
        response = client.post("/transcribe", content=wav_bytes, headers=headers)
        assert response.status_code == 503
        pipeline.asr.transcribe = lambda *args: (_ for _ in ()).throw(
            RuntimeError("secret-provider-payload")
        )
        response = client.post("/transcribe", content=wav_bytes, headers=headers)
        assert response.status_code == 500
        assert "secret-provider-payload" not in response.text


def test_concurrent_http_transcriptions_are_rejected_without_second_engine_call(
    pipeline, wav_bytes
):
    entered = threading.Event()
    finish = threading.Event()
    original = pipeline.asr.transcribe

    def blocking(*args):
        entered.set()
        assert finish.wait(5)
        return original(*args)

    pipeline.asr.transcribe = blocking

    async def scenario():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app(pipeline)), base_url="http://test"
        ) as client:
            first = asyncio.create_task(
                client.post("/transcribe", content=wav_bytes, headers={"Content-Type": "audio/wav"})
            )
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                second = await client.post(
                    "/transcribe", content=wav_bytes, headers={"Content-Type": "audio/wav"}
                )
                assert second.status_code == 409
            finally:
                finish.set()
            assert (await first).status_code == 200

    asyncio.run(scenario())


def test_cli_file_e2e_json_and_output_file(monkeypatch, pipeline, wav_bytes, tmp_path, capsys):
    import contextvoice.app.pipeline as module

    monkeypatch.setattr(module, "create_pipeline", lambda options: pipeline)
    path = tmp_path / "audio.wav"
    path.write_bytes(wav_bytes)
    assert app(["transcribe", str(path), "--repo", ".", "--output", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "rename use state"
    output = tmp_path / "result.txt"
    assert (
        app(["transcribe", str(path), "--format", "annotated", "--output-file", str(output)]) == 0
    )
    assert output.read_text(encoding="utf-8") == "rename use state\n"


def test_cli_refuses_cloud_before_loading_engine(capsys):
    assert app(["transcribe", "unused.wav", "--resolver", "llm", "--model", "cloud/model"]) == 2
    assert "--allow-cloud" in capsys.readouterr().err


def test_cli_refuses_remote_listener_without_token(monkeypatch, capsys):
    monkeypatch.delenv("CONTEXTVOICE_API_TOKEN", raising=False)
    assert app(["serve", "--host", "0.0.0.0"]) == 2
    assert "--allow-remote" in capsys.readouterr().err
