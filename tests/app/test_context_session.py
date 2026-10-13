from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from contextvoice.app.context_session import ContextSessionStore, install_context_session_routes
from contextvoice.app.pipeline import ComponentUnavailable
from contextvoice.app.server import create_app
from contextvoice.context import collector, t3


def payload(thread="thread-a", text="rename useState in AuthProvider.tsx"):
    return {
        "thread_id": thread,
        "project_path": "D:/nonexistent-repo",
        "messages": [{"role": "user", "text": text}],
        "touched_files": ["src/AuthProvider.tsx"],
    }


def test_absolute_ttl_eviction_and_thread_isolation():
    now = [10.0]
    store = ContextSessionStore(max_sessions=2, ttl_seconds=30, clock=lambda: now[0])
    first = store.register(payload())
    now[0] = 20
    second = store.register(payload("thread-b", "change QueryClient"))
    first_bundle, first_meta = store.get(first["context_session_id"])
    second_bundle, second_meta = store.get(second["context_session_id"])
    assert first_meta["thread_id"] == "thread-a"
    assert second_meta["thread_id"] == "thread-b"
    assert "QueryClient" not in {t.text for t in first_bundle.terms}
    assert "useState" not in {t.text for t in second_bundle.terms}
    assert first_meta["expires_in_seconds"] == 20
    now[0] = 40  # Reading at t=20 did not extend the deadline.
    with pytest.raises(ComponentUnavailable, match="unavailable or expired"):
        store.get(first["context_session_id"])
    assert store.get(second["context_session_id"])[1]["expires_in_seconds"] == 10
    third = store.register(payload("thread-c", "use RouterProvider"))
    fourth = store.register(payload("thread-d", "use SchemaParser"))
    with pytest.raises(ComponentUnavailable):
        store.get(second["context_session_id"])
    assert store.get(third["context_session_id"])[1]["thread_id"] == "thread-c"
    assert store.get(fourth["context_session_id"])[1]["thread_id"] == "thread-d"
    with pytest.raises(ComponentUnavailable):
        store.get("wrong-id")
    store.close()
    with pytest.raises(ComponentUnavailable):
        store.get(fourth["context_session_id"])


def test_credentials_and_untrusted_file_paths_are_filtered_without_db(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("DB, snapshot, or filesystem content access is forbidden")

    monkeypatch.setattr(sqlite3, "connect", forbidden)
    monkeypatch.setattr(t3.T3ContextProvider, "snapshot", forbidden)
    monkeypatch.setattr(t3.T3ContextProvider, "_copy", forbidden)
    monkeypatch.setattr(collector._Collector, "read", forbidden)
    data = payload(
        text=(
            "rename useState\nOPENROUTER_API_KEY=SecretCanaryAlpha\n"
            "Authorization: Bearer HeaderCanaryBeta\n"
            'password: {"nested": "NestedCanaryGamma"}\n'
            "-----BEGIN PRIVATE KEY-----\nPrivateCanaryDelta\n-----END PRIVATE KEY-----\n"
            "https://user:UrlCanaryEpsilon@example.org\n"
            "github_pat_CanaryZeta\n"
        )
    )
    data["messages"].append({"role": "tool", "text": "ToolCanaryEta"})
    data["messages"].append({"role": "system", "text": "SystemCanaryTheta"})
    data["touched_files"] = [
        "src/AuthProvider.tsx",
        "src\\AuthProvider.tsx",
        ".env",
        "dir/.env.local",
        "secrets.json",
        "keys/id_rsa",
        "../EscapedFile.ts",
        "C:/AbsoluteFile.ts",
        "//server/share/NetworkFile.ts",
        "https://host/RemoteFile.ts",
        "a.pem",
        "node_modules/IgnoredFile.ts",
        ".git/ConfigFile",
        "src/GoodFile.ts",
    ]
    store = ContextSessionStore()
    metadata = store.register(data)
    bundle, returned = store.get(metadata["context_session_id"])
    serialized = json.dumps(asdict(bundle))
    for canary in (
        "SecretCanaryAlpha",
        "HeaderCanaryBeta",
        "NestedCanaryGamma",
        "PrivateCanaryDelta",
        "UrlCanaryEpsilon",
        "CanaryZeta",
        "ToolCanaryEta",
        "SystemCanaryTheta",
        "EscapedFile",
        "AbsoluteFile",
        "NetworkFile",
        "RemoteFile",
        "IgnoredFile",
        "ConfigFile",
    ):
        assert canary not in serialized
    assert {"useState", "GoodFile.ts", "AuthProvider.tsx"} <= {t.text for t in bundle.terms}
    assert returned["touched_file_count"] == 2
    assert returned["selection"] == "composer_supplied"
    assert returned["ui_active_verified"] is False
    assert not {"messages", "terms", "summary", "snippets", "touched_files"} & metadata.keys()


def test_bounds_keep_newest_messages_and_detach_get_results():
    store = ContextSessionStore()
    data = payload()
    data["messages"] = [{"role": "user", "text": f"OldSentinel{i}"} for i in range(10)] + [
        {"role": "assistant", "text": "NewestSentinel " + "x " * 3000} for _ in range(20)
    ]
    data["touched_files"] = [f"src/TouchFile{i}.tsx" for i in range(300)]
    metadata = store.register(data)
    assert metadata["message_count"] <= 20
    assert metadata["message_chars"] == 24000
    assert metadata["touched_file_count"] == 64
    bundle, returned = store.get(metadata["context_session_id"])
    assert len(bundle.terms) <= 256
    assert len(bundle.snippets) <= 8
    assert all(len(s) <= 500 for s in bundle.snippets)
    assert "OldSentinel" not in json.dumps(asdict(bundle))
    bundle.terms.clear()
    bundle.snippets.append("mutated")
    returned["thread_id"] = "changed"
    again, again_meta = store.get(metadata["context_session_id"])
    assert again.terms
    assert "mutated" not in again.snippets
    assert again_meta["thread_id"] == "thread-a"
    many_terms = payload(text=" ".join(f"QueryClient{i}" for i in range(350)))
    terms_meta = store.register(many_terms)
    assert terms_meta["term_count"] == 256


def test_http_route_preserves_existing_origin_and_token_middleware(pipeline):
    store = ContextSessionStore()
    app = create_app(pipeline, token="offline-token")
    install_context_session_routes(app, store)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.post("/context/session", json=payload()).status_code == 401
        headers = {"Authorization": "Bearer offline-token", "Origin": "https://untrusted.example"}
        assert client.post("/context/session", json=payload(), headers=headers).status_code == 403
        headers["Origin"] = "http://127.0.0.1:8765"
        response = client.post("/context/session", json=payload(), headers=headers)
        assert response.status_code == 201
        assert response.headers["cache-control"] == "no-store"
        metadata = response.json()
        assert "useState" not in response.text
        assert "AuthProvider" not in response.text
        assert store.get(metadata["context_session_id"])[1]["thread_id"] == "thread-a"


def test_http_invalid_and_oversized_payloads_do_not_echo_private_text(monkeypatch):
    app = FastAPI()
    store = ContextSessionStore()
    install_context_session_routes(app, store, max_body_bytes=512)
    headers = {"Content-Type": "application/json"}
    with TestClient(app) as client:
        assert client.post("/context/session", content=b"{}").status_code == 415
        assert client.post("/context/session", content=b"{", headers=headers).status_code == 400
        invalid = payload()
        invalid["messages"] = "PrivatePayloadCanary"
        response = client.post("/context/session", json=invalid)
        assert response.status_code == 422
        assert "PrivatePayloadCanary" not in response.text
        invalid = payload()
        invalid["thread_id"] = "\ud800"
        assert (
            client.post(
                "/context/session", content=json.dumps(invalid), headers=headers
            ).status_code
            == 422
        )
        invalid["thread_id"] = "OPENROUTER_API_KEY=PrivateLabelCanary"
        response = client.post("/context/session", json=invalid)
        assert response.status_code == 422
        assert "PrivateLabelCanary" not in response.text
        assert (
            client.post("/context/session", content=b"x" * 513, headers=headers).status_code == 413
        )
        response = client.post(
            "/context/session", content=b"{}", headers={**headers, "Content-Length": "-1"}
        )
        assert response.status_code == 400

        def unavailable(*args):
            raise RuntimeError("PrivateCollectorCanary")

        monkeypatch.setattr(store, "register", unavailable)
        response = client.post("/context/session", json=payload())
        assert response.status_code == 503
        assert "PrivateCollectorCanary" not in response.text


def test_chunked_body_limit_is_enforced_without_content_length():
    import asyncio

    app = FastAPI()
    install_context_session_routes(app, ContextSessionStore(), max_body_bytes=128)

    async def chunks():
        yield b" " * 100
        yield b" " * 100

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client:
            response = await client.post(
                "/context/session", content=chunks(), headers={"Content-Type": "application/json"}
            )
            assert response.status_code == 413

    asyncio.run(run())


@pytest.mark.parametrize(
    "options", [{"ttl_seconds": 61}, {"ttl_seconds": float("nan")}, {"max_sessions": 9}]
)
def test_configuration_cannot_relax_ram_or_ttl_bounds(options):
    with pytest.raises(ValueError):
        ContextSessionStore(**options)
