"""Wire-level HTTP and ASGI error recovery, with an independently constructed fake ASR."""

import asyncio
import http.client
import socket
import threading
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi.testclient import TestClient

from contextvoice.app.pipeline import Pipeline, PipelineOptions
from contextvoice.app.server import create_app
from contextvoice.types import ContextBundle, Transcript, WordHyp


@pytest.fixture
def rig():
    state = SimpleNamespace(calls=0, invalid=False, collect_failure=False)

    class ASR:
        def transcribe(self, audio, ctx=None):
            state.calls += 1
            words = [WordHyp("safe", 0, 0.02, float("nan"))] if state.invalid else []
            return Transcript("safe local output", words, engine="independent-fake")

    def collect(**kwargs):
        if state.collect_failure:
            raise RuntimeError("PRIVATE-CONTEXT-SENTINEL")
        return ContextBundle()

    pipeline = Pipeline(
        ASR(), options=PipelineOptions(device="cpu", fusion="none"), collector=collect
    )
    return pipeline, state


@pytest.fixture
def live_server(rig, boundaries):
    pipeline, state = rig
    app = create_app(pipeline, token="review-token")
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    boundaries.add(port)
    ready = threading.Event()
    errors = []

    class Server(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            ready.set()

    server = Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            http="h11",
            ws="none",
            proxy_headers=False,
            log_level="critical",
            access_log=False,
        )
    )

    def run():
        try:
            server.run(sockets=[listener])
        except BaseException as exc:  # noqa: BLE001 - report server-thread failures to the test
            errors.append(exc)
            ready.set()

    thread = threading.Thread(target=run, name="final-review-local-server")
    thread.start()
    try:
        assert ready.wait(5), "Local fake server did not start"
        assert not errors
        assert server.started
        yield app, state, port
    finally:
        server.should_exit = True
        thread.join(5)
        listener.close()
        boundaries.discard(port)
        assert not thread.is_alive(), "Review server did not stop"
        assert not errors
        assert app.state.worker.residency["state"] == "closed"


def wire(port, path, headers, *, method="GET", body=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


def test_actual_http_auth_origin_transcription_and_shutdown(live_server, wav_bytes):
    app, state, port = live_server
    good = {"Authorization": "Bearer review-token"}
    assert wire(port, "/health", {})[0] == 401
    assert state.calls == 0
    assert wire(port, "/health", good)[0] == 200
    bad_origin = {**good, "Origin": "http://untrusted.invalid"}
    assert wire(port, "/transcribe", bad_origin, method="POST", body=wav_bytes)[0] == 403
    assert state.calls == 0
    same_origin = {**good, "Origin": f"http://127.0.0.1:{port}", "Content-Type": "audio/wav"}
    status, _, body = wire(port, "/transcribe", same_origin, method="POST", body=wav_bytes)
    assert status == 200
    assert b"safe local output" in body
    assert state.calls == 1
    assert not app.state.worker.residency["session_active"]


@pytest.mark.xfail(
    strict=True, reason="F3: non-ASCII bearer header raises TypeError instead of 401"
)
def test_non_ascii_bearer_is_rejected_without_http_server_error(live_server):
    _, state, port = live_server
    status, _, body = wire(port, "/console/", {"Authorization": "Bearer \xff"})
    # Verify recovery before the acceptance assertion; an xfail cannot hide a crash.
    assert wire(port, "/health", {"Authorization": "Bearer review-token"})[0] == 200
    assert state.calls == 0
    assert b"review-token" not in body
    assert status == 401


@pytest.mark.parametrize("path", ["/health", "/console/", "/console/missing.js", "/openapi.json"])
@pytest.mark.parametrize(
    "credential", ["", "bearer review-token", "Bearer wrong", "Bearer review-token "]
)
def test_ascii_wrong_auth_is_rejected_on_every_route(rig, path, credential):
    pipeline, state = rig
    with TestClient(create_app(pipeline, token="review-token")) as client:
        response = client.get(path, headers={"Authorization": credential})
        assert response.status_code == 401
        assert state.calls == 0


@pytest.mark.parametrize("path", ["/console", "/console/", "/console/missing.js"])
def test_console_rejection_has_security_headers(rig, path):
    pipeline, _ = rig
    with TestClient(create_app(pipeline, token="review-token")) as client:
        response = client.get(path, follow_redirects=False)
        assert response.status_code == 401
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_json_serialization_failure_is_generic_and_recovers(rig, wav_bytes):
    pipeline, state = rig
    with TestClient(create_app(pipeline), raise_server_exceptions=False) as client:
        state.invalid = True
        failed = client.post(
            "/transcribe", content=wav_bytes, headers={"Content-Type": "audio/wav"}
        )
        assert failed.status_code == 500
        assert failed.text == "Internal Server Error"
        assert client.get("/health").json()["busy"] is False
        state.invalid = False
        assert (
            client.post(
                "/transcribe", content=wav_bytes, headers={"Content-Type": "audio/wav"}
            ).status_code
            == 200
        )
        assert state.calls == 2


def test_collector_error_is_generic_and_next_refresh_recovers(rig):
    pipeline, state = rig
    with TestClient(create_app(pipeline)) as client:
        state.collect_failure = True
        failed = client.post("/context/refresh")
        assert failed.status_code == 500
        assert "PRIVATE-CONTEXT" not in failed.text
        assert client.get("/health").json()["busy"] is False
        state.collect_failure = False
        assert client.post("/context/refresh").status_code == 200


@pytest.mark.parametrize(
    "headers,status",
    [
        ([(b"host", b"127.0.0.1:8765")], 401),
        ([(b"host", b"127.0.0.1:8765"), (b"authorization", b"Bearer wrong")], 401),
        (
            [
                (b"host", b"127.0.0.1:8765"),
                (b"authorization", b"Bearer review-token"),
                (b"origin", b"http://untrusted.invalid"),
            ],
            403,
        ),
        (
            [
                (b"host", b"127.0.0.1:8765"),
                (b"authorization", b"Bearer review-token"),
                (b"origin", b"http://127.0.0.1:8765"),
                (b"origin", b"http://127.0.0.1:8765"),
            ],
            403,
        ),
        (
            [
                (b"host", b"127.0.0.1:8765/"),
                (b"authorization", b"Bearer review-token"),
                (b"origin", b"http://127.0.0.1:8765"),
            ],
            403,
        ),
    ],
)
def test_security_rejection_never_receives_audio_body(rig, headers, status):
    pipeline, state = rig
    app = create_app(pipeline, token="review-token")
    sent = []

    async def receive():
        pytest.fail("Rejected auth/origin must not receive the audio body")

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/transcribe",
        "raw_path": b"/transcribe",
        "query_string": b"",
        "root_path": "",
        "server": ("127.0.0.1", 8765),
        "client": ("127.0.0.1", 9000),
        "headers": headers + [(b"content-type", b"audio/wav"), (b"content-length", b"100000")],
    }
    try:
        asyncio.run(app(scope, receive, send))
        assert (
            next(message for message in sent if message["type"] == "http.response.start")["status"]
            == status
        )
        assert state.calls == 0
    finally:
        app.state.worker.close()


def test_schema_remains_local_and_cdn_interactive_docs_stay_disabled(rig):
    pipeline, state = rig
    with TestClient(create_app(pipeline)) as client:
        schema = client.get("/openapi.json")
        assert schema.status_code == 200
        assert "/transcribe" in schema.json()["paths"]
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert state.calls == 0
