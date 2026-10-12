"""Independent real pipeline boundaries using injected ASR, never acoustic models."""

from fastapi.testclient import TestClient

from scripts.final_console_check import ROOT, build_app, wav_bytes


def test_exact_checkout_assets_and_import():
    app = build_app()
    with TestClient(app, base_url="http://127.0.0.1:18935") as client:
        state = client.get("/__final/state").json()
        assert state["assets"] == str(ROOT / "web")
        assert state["server_import"].startswith(str(ROOT / "src"))
        for path in (
            "",
            "console.mjs",
            "console.css",
            "audio.mjs",
            "protocol.mjs",
            "recorder-worklet.js",
            "mark.svg",
        ):
            response = client.get("/console/" + path)
            assert response.status_code == 200
            assert response.content == (ROOT / "web" / (path or "index.html")).read_bytes()
            assert "script-src 'self'" in response.headers["content-security-policy"]
            assert "unsafe-inline" not in response.headers["content-security-policy"]
            assert response.headers["x-content-type-options"] == "nosniff"
        assert not app.state.fixture.calls


def test_real_pipeline_accepts_60_rejects_61_before_asr():
    app = build_app()
    with TestClient(app, base_url="http://127.0.0.1:18935") as client:
        headers = {"Content-Type": "audio/wav"}
        response = client.post(
            "/transcribe?output=json", content=wav_bytes(60, 16000, 1), headers=headers
        )
        assert response.status_code == 200
        assert response.json()["rich"]["base"]["engine"] == "final-console-synthetic-ASR"
        assert response.json()["plain"] == "rename useState in App.tsx"
        assert "useState 0.90 | use state 0.40" in response.json()["annotated"]
        assert app.state.fixture.calls == [
            {"frames": 960000, "dtype": "float32", "shape": [960000]}
        ]
        response = client.post(
            "/transcribe?output=json", content=wav_bytes(61, 16000, 1), headers=headers
        )
        assert response.status_code == 422
        assert "duration limit" in response.json()["detail"]
        assert len(app.state.fixture.calls) == 1
