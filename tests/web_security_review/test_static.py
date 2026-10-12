"""Static containment and policy on redirects, cache/range responses and invalid paths."""

import pytest
from fastapi.testclient import TestClient


def policy(response):
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["x-content-type-options"] == "nosniff"
    csp = response.headers["content-security-policy"]
    for directive in (
        "script-src 'self'",
        "style-src 'self'",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
    ):
        assert directive in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp


@pytest.mark.parametrize(
    "path",
    [
        "%2e%2e/private.txt",
        "..%5cprivate.txt",
        "%2e%2e%2fprivate.txt",
        "%252e%252e/private.txt",
        "%00",
        "C:%5cprivate.txt",
        "%2fprivate.txt",
    ],
)
def test_invalid_and_windows_traversal_paths_never_serve_outside_assets(boundary_app, path):
    build, pipeline, assets = boundary_app
    (assets.parent / "private.txt").write_text("review sentinel outside assets")
    with TestClient(build()) as client:
        response = client.get("/console/" + path)
        assert response.status_code == 404
        assert "review sentinel" not in response.text
        policy(response)
    assert pipeline.collections == pipeline.transcriptions == 0


@pytest.mark.parametrize("directory", [False, True])
def test_external_symlink_does_not_serve_target(boundary_app, directory):
    build, _, assets = boundary_app
    target = assets.parent / "outside"
    target.mkdir()
    secret = target / "private.txt"
    secret.write_text("review sentinel outside assets")
    link = assets / "link"
    try:
        link.symlink_to(target if directory else secret, target_is_directory=directory)
    except OSError as exc:
        pytest.skip(f"Host cannot create temporary symlink: {exc.winerror}")
    with TestClient(build()) as client:
        response = client.get("/console/link/private.txt" if directory else "/console/link")
        assert response.status_code == 404
        policy(response)


def test_windows_directory_junction_does_not_serve_external_target(boundary_app):
    import _winapi

    build, _, assets = boundary_app
    target = assets.parent / "outside-junction"
    target.mkdir()
    (target / "private.txt").write_text("review sentinel outside assets")
    link = assets / "junction"
    _winapi.CreateJunction(str(target), str(link))
    try:
        with TestClient(build()) as client:
            response = client.get("/console/junction/private.txt")
            assert response.status_code == 404
            assert "review sentinel" not in response.text
            policy(response)
    finally:
        # Delete the checked junction itself, never recursively traverse its target.
        assert link.parent.resolve() == assets.resolve()
        link.rmdir()


def test_cache_range_head_method_and_auth_failures_retain_policy(boundary_app):
    build, _, _ = boundary_app
    with TestClient(build(), base_url="http://127.0.0.1:8765") as client:
        asset = client.get("/console/local.js")
        policy(asset)
        for method, path, headers, status in [
            ("GET", "/console", {}, 307),
            ("HEAD", "/console/local.js", {}, 200),
            ("GET", "/console/local.js", {"If-None-Match": asset.headers["etag"]}, 304),
            ("GET", "/console/local.js", {"Range": "bytes=0-3"}, 206),
            ("GET", "/console/local.js", {"Range": "bytes=99999-"}, 416),
            ("POST", "/console/local.js", {}, 405),
            ("GET", "/console/local.js", {"Origin": "null"}, 403),
        ]:
            response = client.request(method, path, headers=headers, follow_redirects=False)
            assert response.status_code == status
            policy(response)
    with TestClient(build(token="review-only-token")) as client:
        response = client.get("/console/local.js")
        assert response.status_code == 401
        policy(response)
