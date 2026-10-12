"""Console static routing and response policy; no browser or real frontend dependency."""

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "path,status",
    [
        ("/console", 307),
        ("/console/", 200),
        ("/console/console.js", 200),
        ("/console/missing", 404),
    ],
)
def test_checkout_console_assets_and_headers(lazy_app, console_assets, path, status):
    build, state = lazy_app
    with TestClient(build(), base_url="http://localhost:8765") as client:
        response = client.get(path, follow_redirects=False)
        assert response.status_code == status
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["x-content-type-options"] == "nosniff"
        csp = response.headers["content-security-policy"]
        assert "default-src 'self'" in csp
        assert "connect-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "unsafe-inline" not in csp
        assert "access-control-allow-origin" not in response.headers
        if path == "/console":
            assert response.headers["location"] == "http://localhost:8765/console/"
        elif path == "/console/":
            assert "checkout" in response.text
        assert client.get("/health").status_code == 200
    assert state.loads == 0


def test_packaged_console_fallback(lazy_app, console_assets):
    source, _ = console_assets
    (source / "index.html").unlink()
    build, state = lazy_app
    with TestClient(build()) as client:
        assert "packaged" in client.get("/console/").text
    assert state.loads == 0


def test_api_only_install_has_no_console_mount(lazy_app, console_assets):
    for directory in console_assets:
        (directory / "index.html").unlink()
    build, state = lazy_app
    with TestClient(build()) as client:
        assert client.get("/console/").status_code == 404
        assert client.get("/health").status_code == 200
    assert state.loads == 0


@pytest.mark.parametrize(
    "headers,status",
    [
        ({}, 401),
        ({"Origin": "http://localhost:8765", "Referer": "http://localhost:8765/console/"}, 401),
        ({"Origin": "null", "Authorization": "Bearer offline-token"}, 403),
        ({"Authorization": "Bearer offline-token"}, 200),
    ],
)
def test_console_does_not_bypass_configured_token(lazy_app, console_assets, headers, status):
    build, state = lazy_app
    with TestClient(build(token="offline-token"), base_url="http://localhost:8765") as client:
        response = client.get("/console/", headers=headers)
        assert response.status_code == status
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["x-content-type-options"] == "nosniff"
    assert state.loads == 0


def test_console_cannot_serve_source_files(lazy_app, console_assets):
    source, _ = console_assets
    (source.parent / "private.txt").write_text("outside assets", encoding="utf-8")
    build, state = lazy_app
    with TestClient(build()) as client:
        assert client.get("/console/%2e%2e/private.txt").status_code == 404
        assert client.get("/console/%2e%2e/src/contextvoice/app/server.py").status_code == 404
    assert state.loads == 0
