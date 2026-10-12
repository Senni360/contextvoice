"""Behavioral checks across routes, including rejection before ASGI body consumption."""

import asyncio

import pytest
from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware


@pytest.mark.parametrize(
    "path", ["/transcribe", "/context/refresh", "/console/", "/docs", "/openapi.json", "/missing"]
)
@pytest.mark.parametrize("origin", ["https://foreign.invalid", "null"])
def test_foreign_request_rejected_without_receiving_body(boundary_app, path, origin):
    build, pipeline, _ = boundary_app
    app = build()
    messages = []

    async def receive():
        raise AssertionError("A rejected request consumed its submitted body")

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "root_path": "",
        "server": ("127.0.0.1", 8765),
        "client": ("127.0.0.1", 12345),
        "headers": [
            (b"host", b"127.0.0.1:8765"),
            (b"origin", origin.encode()),
            (b"content-type", b"application/json"),
        ],
    }
    asyncio.run(app(scope, receive, send))
    assert messages[0]["status"] == 403
    assert pipeline.collections == pipeline.transcriptions == 0
    app.state.worker.close()


@pytest.mark.parametrize(
    "path",
    [
        "/health",
        "/transcribe",
        "/context/refresh",
        "/console",
        "/console/local.js",
        "/docs",
        "/redoc",
        "/docs/oauth2-redirect",
        "/openapi.json",
        "/missing",
    ],
)
@pytest.mark.parametrize("substitute", ["query", "cookie", "forwarded"])
def test_no_authentication_exemption_or_substitute(boundary_app, path, substitute):
    build, pipeline, _ = boundary_app
    headers = {"Origin": "http://127.0.0.1:8765"}
    if substitute == "query":
        path += "?token=review-only-token&authorization=Bearer%20review-only-token"
    elif substitute == "cookie":
        headers["Cookie"] = "token=review-only-token; authorization=Bearer review-only-token"
    else:
        headers["X-Forwarded-Authorization"] = "Bearer review-only-token"
    with TestClient(build(token="review-only-token"), base_url="http://127.0.0.1:8765") as client:
        response = client.request(
            "POST" if path.startswith(("/transcribe", "/context")) else "GET",
            path,
            headers=headers,
            follow_redirects=False,
        )
        assert response.status_code == 401
        assert "access-control-allow-origin" not in response.headers
    assert pipeline.collections == pipeline.transcriptions == 0


@pytest.mark.parametrize("origin", ["https://foreign.invalid", "http://127.0.0.1:8765", "null"])
def test_forwarded_host_cannot_replace_raw_host(boundary_app, origin):
    build, pipeline, _ = boundary_app
    app = build()
    wrapped = ProxyHeadersMiddleware(app, trusted_hosts="127.0.0.1")
    with TestClient(
        wrapped, base_url="http://foreign.invalid:8765", client=("127.0.0.1", 12345)
    ) as client:
        response = client.post(
            "/context/refresh",
            headers={
                "Origin": origin,
                "X-Forwarded-Host": "127.0.0.1:8765",
                "X-Forwarded-Proto": "https",
                "Forwarded": "host=127.0.0.1:8765;proto=https",
            },
        )
        assert response.status_code == 403
    app.state.worker.close()
    assert pipeline.collections == pipeline.transcriptions == 0


@pytest.mark.parametrize("content_type", ["text/plain", "application/json", "audio/wav"])
@pytest.mark.parametrize("path", ["/transcribe", "/context/refresh"])
def test_cross_origin_simple_and_preflight_submissions_do_not_reach_pipeline(
    boundary_app, path, content_type
):
    build, pipeline, _ = boundary_app
    with TestClient(build(), base_url="http://127.0.0.1:8765") as client:
        headers = {"Origin": "http://127.0.0.1:8766", "Content-Type": content_type}
        assert (
            client.post(path, headers=headers, content=b"untrusted submission").status_code == 403
        )
        response = client.options(
            path,
            headers={
                "Origin": headers["Origin"],
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert response.status_code == 403
        assert not any(name.startswith("access-control-") for name in response.headers)
    assert pipeline.collections == pipeline.transcriptions == 0
