"""Offline transport/lifetime regressions: real TCP plus cancelled ASGI admission."""

import asyncio
import importlib.util
import io
import json
import sys
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from contextvoice.app.pipeline import PipelineOptions
from contextvoice.app.server import create_app
from contextvoice.types import ContextBundle, Term

SPEC = importlib.util.spec_from_file_location(
    "warm_http_probe", Path(__file__).resolve().parents[2] / "scripts/warm_http_probe.py"
)
probe = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = probe
SPEC.loader.exec_module(probe)


@pytest.fixture
def wav():
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    return buffer.getvalue()


def api_with_mock():
    api = create_app(
        options=PipelineOptions(
            asr="warm_http_probe:MockASR",
            device="cpu",
            fusion="auto",
            fusion_mode="conservative",
            asr_hints=False,
            keep_model_loaded=True,
        )
    )
    calls = []

    def collect(repo=None, markdown=None, chat=None):
        calls.append(repo)
        return ContextBundle(terms=[Term("useState")])

    api.state.pipeline.collector = collect
    return api, calls


def test_real_tcp_lazy_invalid_context_cache_and_shutdown(wav):
    api, collected = api_with_mock()
    engine = None
    with probe.loopback(api) as (url, _), httpx.Client(timeout=5, trust_env=False) as client:
        assert client.get(url + "/health").json()["asr_residency"]["state"] == "idle"
        for body, mime, expected in (
            (b"", "audio/wav", 422),
            (b"bad", "audio/wav", 422),
            (wav, "text/plain", 415),
        ):
            assert (
                client.post(
                    url + "/transcribe", content=body, headers={"Content-Type": mime}
                ).status_code
                == expected
            )
        assert (
            client.post(
                url + "/transcribe?output=bad", content=wav, headers={"Content-Type": "audio/wav"}
            ).status_code
            == 422
        )
        assert api.state.pipeline.asr.instance is None
        assert client.post(url + "/context/refresh", params={"repo": "mock"}).status_code == 200
        assert api.state.pipeline.asr.instance is None
        for mode in ("cached", "fresh"):
            response = client.post(
                url + "/transcribe",
                params={"repo": "mock", "refresh_context": mode == "fresh"},
                content=wav,
                headers={"Content-Type": "audio/wav"},
            )
            assert response.status_code == 200
            payload = response.json()
            assert payload["stage_status"]["context"] == ("hit" if mode == "cached" else "refresh")
            assert payload["stage_status"]["asr_hints"] == "disabled"
            assert "fusion" in payload["timings_ms"]
        engine = api.state.pipeline.asr.instance
        assert engine.loaded and engine.loads == 1 and engine.calls == 2
        health = client.get(url + "/health").json()
        assert health["asr_residency"]["session_active"]
        assert not health["asr_residency"]["gpu_exclusive"]
        assert len(collected) == 2
    assert not engine.loaded and engine.exits == 1
    assert api.state.pipeline.asr.instance is None
    assert api.state.worker.residency["state"] == "closed"


def test_repeated_asgi_cancel_keeps_http_admission_until_native_drain(wav):
    async def experiment():
        api, _ = api_with_mock()
        engine = api.state.pipeline.asr._get()
        engine.finish = threading.Event()
        transport = httpx.ASGITransport(app=api)
        async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:
            request = asyncio.create_task(
                client.post(
                    "/transcribe",
                    content=wav,
                    headers={"Content-Type": "audio/wav"},
                )
            )
            try:
                assert await asyncio.to_thread(engine.started.wait, 3)
                for _ in range(4):
                    request.cancel()
                    await asyncio.sleep(0.01)
                    assert not request.done()
                    response = await client.post(
                        "/transcribe",
                        content=wav,
                        headers={"Content-Type": "audio/wav"},
                    )
                    assert response.status_code == 409
                assert engine.calls == 1 and engine.loaded
                engine.finish.set()
                with pytest.raises(asyncio.CancelledError):
                    await request
                assert not engine.loaded and engine.exits == 1
                assert api.state.worker.residency["state"] == "idle"
                assert not (await client.get("/health")).json()["busy"]
                assert (
                    await client.post(
                        "/transcribe",
                        content=wav,
                        headers={"Content-Type": "audio/wav"},
                    )
                ).status_code == 200
            finally:
                engine.finish.set()
                await asyncio.to_thread(api.state.worker.close)

    asyncio.run(experiment())


def test_tcp_disconnect_keeps_busy_until_accepted_inference_finishes(wav):
    # A TCP disconnect is not an ASGI task cancellation; document their distinct behavior.
    api, _ = api_with_mock()
    engine = api.state.pipeline.asr._get()
    engine.finish = threading.Event()
    with probe.loopback(api) as (url, _):
        import socket

        port = int(url.rsplit(":", 1)[1])
        connection = socket.create_connection(("127.0.0.1", port), timeout=3)
        try:
            connection.sendall(
                f"POST /transcribe HTTP/1.1\r\nHost: localhost\r\nContent-Type: audio/wav\r\n"
                f"Content-Length: {len(wav)}\r\n\r\n".encode()
                + wav
            )
            assert engine.started.wait(3)
            connection.close()
            with httpx.Client(timeout=5, trust_env=False) as client:
                assert client.get(url + "/health").json()["busy"]
                assert (
                    client.post(
                        url + "/transcribe", content=wav, headers={"Content-Type": "audio/wav"}
                    ).status_code
                    == 409
                )
                assert engine.calls == 1
                engine.finish.set()
                for _ in range(100):
                    if not client.get(url + "/health").json()["busy"]:
                        break
                    threading.Event().wait(0.01)
                assert not client.get(url + "/health").json()["busy"]
                assert engine.loaded  # Successful server job stays warm despite socket disconnect.
        finally:
            connection.close()
            engine.finish.set()
    assert not engine.loaded


@pytest.mark.parametrize(
    "mutation",
    [
        {"authorized": False},
        {"worker": "other"},
        {"engines": []},
        {"lifetimes": ["cold"]},
        {"max_seconds": 30},
        {"expires_at": "2000-01-01T00:00:00Z"},
    ],
)
def test_authorization_rejects_wrong_or_expired_scope(tmp_path, mutation):
    now = datetime.now(UTC)
    grant = {
        "authorized": True,
        "worker": "warm-http",
        "engines": ["whisper"],
        "lifetimes": ["warm"],
        "max_seconds": 180,
        "not_before": (now - timedelta(seconds=1)).isoformat(),
        "expires_at": (now + timedelta(seconds=200)).isoformat(),
    }
    grant.update(mutation)
    path = tmp_path / "grant.json"
    path.write_text(json.dumps(grant), encoding="utf-8")
    with pytest.raises(ValueError):
        probe.authorize("whisper", True, 180, path=path, now=now)


def test_summary_preserves_partial_denominators_and_first_use():
    metrics = {
        "target_hits": 1,
        "target_count": 2,
        "term_fa": 1,
        "word_errors": 2,
        "reference_words": 10,
    }
    rows = [
        {
            "context_mode": "cached",
            "status": 200,
            "metrics": metrics,
            "first_model_use": True,
            "wall_ms": 9000,
            "precollect_ms": 500,
        },
        {
            "context_mode": "cached",
            "status": 200,
            "metrics": metrics,
            "first_model_use": False,
            "wall_ms": 1000,
            "precollect_ms": 500,
        },
        {"context_mode": "cached", "status": 500},
    ]
    summary = probe.summarize(rows)
    assert summary["fresh"]["successful"] == 0
    value = summary["cached"]
    assert value["successful"] == 2 and value["expected"] == 12 and not value["complete"]
    assert value["term_acc"] == 0.5 and value["wer"] == 0.2
    assert value["first_model_use_ms"] == 9000
    assert value["steady_http"]["p95_ms"] == 1000
    assert value["http_plus_precollection"]["p50_ms"] == 5500


def test_authorization_accepts_explicit_live_grant_and_rejects_missing(tmp_path):
    now = datetime.now(UTC)
    path = tmp_path / "grant.json"
    with pytest.raises(FileNotFoundError):
        probe.authorize("whisper", True, 180, path=path, now=now)
    grant = {
        "authorized": True,
        "worker": "warm-http",
        "engines": ["whisper"],
        "lifetimes": ["warm"],
        "max_seconds": 180,
        "not_before": (now - timedelta(seconds=1)).isoformat(),
        "expires_at": (now + timedelta(seconds=200)).isoformat(),
    }
    path.write_text(json.dumps(grant), encoding="utf-8")
    assert probe.authorize("whisper", True, 180, path=path, now=now)["sha256"] == probe.digest(path)
    grant["not_before"] = "2026-10-12T00:00:00"
    path.write_text(json.dumps(grant), encoding="utf-8")
    with pytest.raises(ValueError, match="timezone"):
        probe.authorize("whisper", True, 180, path=path, now=now)


def test_batch_shares_one_180_second_deadline_and_waits_for_exit(monkeypatch, tmp_path):
    from types import SimpleNamespace

    clock = [0.0]
    calls = []
    monkeypatch.setattr(probe, "RUN", tmp_path)
    monkeypatch.setattr(probe.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(probe, "authorize", lambda *args: {})
    monkeypatch.setattr(probe, "load_selection", lambda *args: [])

    def supervise(args):
        calls.append((args.engine, args.max_seconds))
        clock[0] += 70 if args.engine == "whisper" else 50
        probe.write_json(
            args.output.with_suffix(".supervisor.json"),
            {
                "process_exited": True,
                "gpu_lock_acquirable_after_exit": True,
            },
        )
        return 0

    monkeypatch.setattr(probe, "supervise", supervise)
    args = SimpleNamespace(warm=True, max_seconds=180, selection=Path("unused"))
    assert probe.batch(args) == 0
    assert calls == [("whisper", 90), ("parakeet", 109)]
    report = json.loads((tmp_path / "gpu-complete.json").read_text())
    assert report["wall_ms"] == 120000
    assert report["status"] == "complete"


def test_first_response_timeout_records_attempt_and_native_release(monkeypatch, tmp_path, wav):
    from types import SimpleNamespace

    import contextvoice.app.server

    api, _ = api_with_mock()
    monkeypatch.setattr(contextvoice.app.server, "create_app", lambda **kwargs: api)
    monkeypatch.setattr(probe, "authorize", lambda *args: {})
    monkeypatch.setattr(probe, "DATA", tmp_path)
    audio = tmp_path / "input.wav"
    audio.write_bytes(wav)
    selection = tmp_path / "selection.json"
    selection.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        probe,
        "load_selection",
        lambda *args: [
            {
                "id": "mock-dev",
                "context_id": "repo-mock",
                "audio_path": str(audio),
                "audio_sha256": probe.digest(audio),
                "text": "offline",
                "target_terms": [],
            }
        ],
    )
    client_type = httpx.Client

    class TimeoutClient(client_type):
        def post(self, url, **kwargs):
            response = super().post(url, **kwargs)
            if str(url).endswith("/transcribe") and kwargs.get("content") == wav:
                raise httpx.ReadTimeout("synthetic lost first response")
            return response

    monkeypatch.setattr(httpx, "Client", TimeoutClient)
    output = tmp_path / "result.json"
    args = SimpleNamespace(
        engine="whisper",
        warm=True,
        max_seconds=45,
        selection=selection,
        stop_file=tmp_path / "stop",
        output=output,
    )
    assert probe.child(args) == 1
    report = json.loads(output.read_text())
    assert report["failure_type"] == "ReadTimeout"
    assert report["failed_request"] == {
        "id": "mock-dev",
        "context_mode": "cached",
        "route": "/transcribe",
    }
    assert report["shutdown"]["native_loaded"] is False
    assert report["shutdown"]["worker_closed"]
    assert report["summary"]["cached"]["successful"] == 0
