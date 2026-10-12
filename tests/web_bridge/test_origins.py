"""Exercise the browser boundary through the real API and mocked lazy engine."""

import io

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "base_url,origin",
    [
        ("http://localhost:8765", "http://localhost:8765"),
        ("http://127.0.0.1:8765", "http://127.0.0.1:8765"),
        ("http://[::1]:8765", "http://[::1]:8765"),
        ("http://localhost", "http://LOCALHOST:80"),
        ("http://127.0.0.1:80", "http://127.0.0.1"),
        ("https://[::1]", "https://[::1]:443"),
        ("https://localhost:443", "https://localhost"),
    ],
)
def test_same_literal_loopback_origin_can_use_existing_api(lazy_app, wav_bytes, base_url, origin):
    build, state = lazy_app
    with TestClient(build(), base_url=base_url) as client:
        headers = {"Origin": origin, "Content-Type": "audio/wav"}
        health = client.get("/health", headers=headers)
        assert health.status_code == 200
        assert health.json()["local_only"] is True
        assert state.loads == 0
        refresh = client.post("/context/refresh", headers=headers)
        assert refresh.status_code == 200
        assert state.loads == 0
        response = client.post("/transcribe", content=wav_bytes, headers=headers)
        assert response.status_code == 200
        assert response.json()["text"] == "offline console transcript"
        assert "access-control-allow-origin" not in response.headers
    assert state.loads == state.calls == 1


@pytest.mark.parametrize(
    "origin",
    [
        "",
        "null",
        "https://untrusted.example",
        "http://localhost",
        "http://localhost:80",
        "https://localhost:8765",
        "http://localhost:8766",
        "http://127.0.0.1:8765",
        "http://[::1]:8765",
        "http://user@localhost:8765",
        "http://user:pass@localhost:8765",
        "http://localhost:8765/",
        "http://localhost:8765/console/",
        "http://localhost:8765?",
        "http://localhost:8765?x=y",
        "http://localhost:8765#",
        "http://localhost:8765#fragment",
        "http://localhost.evil:8765",
        "http://localhost.:8765",
        "http://localhost:8765.evil",
        "http://localhost:65536",
        "http://localhost:",
        "http://localhost:0",
        "http://localhost:8765\\evil",
        "http://localhost%2e:8765",
        "http://2130706433:8765",
        "http://127.1:8765",
        "http://[0:0:0:0:0:0:0:1]:8765",
        "file://localhost:8765",
        "//localhost:8765",
        " http://localhost:8765",
        "http://localhost:8765 ",
        "http://localhost:8765, http://localhost:8765",
        "http://localhost:8765\n",
    ],
)
def test_malicious_or_foreign_origin_rejected_before_loading(lazy_app, wav_bytes, origin):
    build, state = lazy_app
    with TestClient(build(), base_url="http://localhost:8765") as client:
        response = client.post(
            "/transcribe",
            content=wav_bytes,
            headers={"Origin": origin, "Content-Type": "audio/wav"},
        )
        assert response.status_code == 403
        assert "access-control-allow-origin" not in response.headers
    assert state.loads == state.calls == 0


@pytest.mark.parametrize(
    "base_url,origin",
    [
        ("http://localhost:443", "http://localhost"),
        ("https://localhost:80", "https://localhost"),
        ("http://127.0.0.1.nip.io:8765", "http://127.0.0.1.nip.io:8765"),
        ("http://evil.example:8765", "http://evil.example:8765"),
        ("http://localhost.evil:8765", "http://localhost.evil:8765"),
        ("http://localhost.:8765", "http://localhost.:8765"),
        ("http://127.0.0.2:8765", "http://127.0.0.2:8765"),
        ("http://[::ffff:127.0.0.1]:8765", "http://[::ffff:127.0.0.1]:8765"),
    ],
)
def test_rebinding_and_wrong_default_ports_are_rejected(lazy_app, base_url, origin):
    build, state = lazy_app
    with TestClient(build(), base_url=base_url) as client:
        assert client.post("/context/refresh", headers={"Origin": origin}).status_code == 403
    assert state.loads == 0


@pytest.mark.parametrize("header", ["Origin", "Host"])
def test_duplicate_authority_headers_are_rejected(lazy_app, header):
    build, state = lazy_app
    headers = [("Origin", "http://localhost:8765")]
    if header == "Origin":
        headers.append(("Origin", "http://localhost:8765"))
    else:
        headers.extend([("Host", "localhost:8765"), ("Host", "localhost:8765")])
    with TestClient(build(), base_url="http://localhost:8765") as client:
        assert client.get("/health", headers=headers).status_code == 403
    assert state.loads == 0


@pytest.mark.parametrize(
    "host",
    [
        "localhost:8765/",
        "localhost:8765/console/",
        "localhost:8765?",
        "localhost:8765?x=y",
        "localhost:8765#",
        "localhost:8765#fragment",
        "user@localhost:8765",
        "localhost:8765\\evil",
        "localhost:8765 ",
        "localhost.:8765",
        "localhost.evil:8765",
        "127.0.0.1.nip.io:8765",
        "localhost:65536",
        "localhost:",
        "[::1",
        "localhost:80",
    ],
)
def test_raw_host_cannot_hide_nonliteral_authority(lazy_app, host):
    build, state = lazy_app
    with TestClient(build(), base_url="http://localhost:8765") as client:
        response = client.get("/health", headers={"Origin": "http://localhost:8765", "Host": host})
        assert response.status_code == 403
    assert state.loads == 0


@pytest.mark.parametrize("warm", [False, True])
def test_same_origin_health_preserves_lazy_residency_keys(lazy_app, warm):
    build, state = lazy_app
    with TestClient(build(warm=warm), base_url="http://localhost:8765") as client:
        health = client.get("/health", headers={"Origin": "http://localhost:8765"}).json()
        assert health["engines"]["keep_model_loaded"] is warm
        assert health["asr_residency"] == {
            "enabled": warm,
            "state": "idle" if warm else "disabled",
            "session_active": False,
            "device": None,
            "gpu_exclusive": False,
        }
    assert state.loads == state.calls == 0


@pytest.mark.parametrize("authorization", [None, "Bearer wrong", "offline-token"])
def test_origin_and_referer_do_not_supply_bearer_authorization(lazy_app, wav_bytes, authorization):
    build, state = lazy_app
    headers = {
        "Origin": "http://localhost:8765",
        "Referer": "http://localhost:8765/console/",
        "Content-Type": "audio/wav",
    }
    if authorization:
        headers["Authorization"] = authorization
    with TestClient(build(token="offline-token"), base_url="http://localhost:8765") as client:
        assert client.get("/health", headers=headers).status_code == 401
        assert client.post("/transcribe", content=wav_bytes, headers=headers).status_code == 401
        assert client.post("/context/refresh", headers=headers).status_code == 401
    assert state.loads == state.calls == 0


def test_bearer_token_remains_required_and_does_not_permit_foreign_origin(lazy_app, wav_bytes):
    build, state = lazy_app
    headers = {"Authorization": "Bearer offline-token", "Content-Type": "audio/wav"}
    with TestClient(build(token="offline-token"), base_url="http://localhost:8765") as client:
        headers["Origin"] = "null"
        assert client.post("/transcribe", content=wav_bytes, headers=headers).status_code == 403
        headers["Origin"] = "http://localhost:8765"
        assert client.post("/transcribe", content=wav_bytes, headers=headers).status_code == 200
    assert state.loads == state.calls == 1


def test_native_no_origin_remains_compatible(lazy_app, wav_bytes):
    build, state = lazy_app
    with TestClient(build(token="offline-token")) as client:
        headers = {"Authorization": "Bearer offline-token", "Content-Type": "audio/wav"}
        assert client.post("/transcribe", content=wav_bytes, headers=headers).status_code == 200
    assert state.loads == state.calls == 1


@pytest.mark.parametrize(
    "body,content_type,query,status",
    [
        (b"bad", "text/plain", "", 415),
        (b"", "audio/wav", "", 422),
        (b"bad", "audio/wav", "", 422),
        (b"bad", "audio/wav", "?output=invalid", 422),
    ],
)
def test_same_origin_invalid_audio_stays_lazy(lazy_app, body, content_type, query, status):
    build, state = lazy_app
    with TestClient(build(), base_url="http://localhost:8765") as client:
        response = client.post(
            "/transcribe" + query,
            content=body,
            headers={"Origin": "http://localhost:8765", "Content-Type": content_type},
        )
        assert response.status_code == status
    assert state.loads == state.calls == 0


@pytest.mark.parametrize("declared_length,status", [("invalid", 400), ("10000", 413)])
def test_same_origin_invalid_length_stays_lazy(lazy_app, wav_bytes, declared_length, status):
    build, state = lazy_app
    with TestClient(
        build(max_audio_bytes=len(wav_bytes)), base_url="http://localhost:8765"
    ) as client:
        response = client.post(
            "/transcribe",
            content=wav_bytes,
            headers={
                "Origin": "http://localhost:8765",
                "Content-Type": "audio/wav",
                "Content-Length": declared_length,
            },
        )
        assert response.status_code == status
    assert state.loads == state.calls == 0


def test_default_sixty_second_limit_stays_lazy(lazy_app):
    build, state = lazy_app
    output = io.BytesIO()
    sf.write(output, np.zeros(60 * 16000 + 1, dtype=np.float32), 16000, format="WAV")
    with TestClient(build(), base_url="http://localhost:8765") as client:
        response = client.post(
            "/transcribe",
            content=output.getvalue(),
            headers={"Origin": "http://localhost:8765", "Content-Type": "audio/wav"},
        )
        assert response.status_code == 422
        assert "duration limit" in response.json()["detail"]
    assert state.loads == state.calls == 0
