"""Live T3 app wiring with fake snapshots; no access to the installed T3 app/data."""

import json
import sys
import threading
from dataclasses import replace
from types import ModuleType, SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from contextvoice.app.desktop import RemoteTranscriber
from contextvoice.app.pipeline import CloudNotAllowed, ComponentUnavailable, PipelineOptions
from contextvoice.app.server import LiveT3Context, create_app
from contextvoice.cli import app, build_parser
from contextvoice.types import ContextBundle, Term


class FakeProvider:
    def __init__(self):
        self.calls = []
        self.thread = "recent-1"
        self.term = "AuthProvider"
        self.fail = False
        self.closed = 0

    def close(self):
        self.closed += 1

    def __call__(self, *, thread_id=None):
        self.calls.append(thread_id)
        self.requested = thread_id
        return self

    def snapshot(self):
        if self.fail:
            raise RuntimeError("private-message-or-credential")
        return SimpleNamespace(
            thread_id=self.requested or self.thread,
            project_path="D:/projects/current-worktree",
            messages=["private-live-conversation"],
            touched_files=["src/auth.py"],
            context=ContextBundle(
                terms=[Term(self.term)],
                snippets=["private-live-conversation"],
                summary="private-live-summary",
            ),
        )


def post_audio(client, wav_bytes, query=""):
    return client.post(
        "/transcribe" + query, content=wav_bytes, headers={"Content-Type": "audio/wav"}
    )


def test_live_http_refreshes_and_follows_inferred_thread_without_claiming_ui_focus(
    pipeline, wav_bytes
):
    provider = FakeProvider()
    seen = []
    # Inspect provided contexts directly without replacing the pipeline's result contract.
    original = pipeline.transcribe

    def transcribe(*args, **kwargs):
        seen.append(kwargs["ctx"])
        return original(*args, **kwargs)

    pipeline.transcribe = transcribe
    application = create_app(pipeline, follow_t3=True, t3_provider_factory=provider)
    with TestClient(application) as client:
        assert client.get("/health").json()["context_metadata"]["status"] == "pending"
        assert provider.calls == []  # Health never reads DBs or loads models.
        first = post_audio(client, wav_bytes).json()
        provider.thread = "recent-2"
        provider.term = "useEffect"
        second = post_audio(client, wav_bytes).json()
        health = client.get("/health").json()["context_metadata"]
    assert provider.calls == [None]
    assert provider.closed == 1
    assert [ctx.terms[0].text for ctx in seen] == ["AuthProvider", "useEffect"]
    assert first["context_metadata"]["thread_id"] == "recent-1"
    assert second["context_metadata"]["thread_id"] == "recent-2"
    assert health["selection"] == "inferred_recent_thread"
    assert health["ui_active_verified"] is False
    assert health["message_count"] == health["touched_file_count"] == 1
    assert health["term_count"] == 1
    assert second["timings_ms"]["t3_context"] >= 0
    assert "private-live" not in json.dumps(first)
    assert "private-live" not in json.dumps(health)
    assert first["context"] == {"terms": [], "snippets": [], "summary": ""}


def test_exact_pin_request_override_and_opt_out_are_independent(pipeline, wav_bytes):
    provider = FakeProvider()
    application = create_app(pipeline, t3_thread="pinned", t3_provider_factory=provider)
    with TestClient(application) as client:
        pinned = post_audio(client, wav_bytes).json()["context_metadata"]
        other = post_audio(client, wav_bytes, "?t3_thread=other").json()["context_metadata"]
        assert post_audio(client, wav_bytes, "?follow_t3=false").status_code == 200
        health = client.get("/health").json()["context_metadata"]
    assert provider.calls == ["pinned", "other"]
    assert pinned["selection"] == other["selection"] == "explicit_thread"
    assert other["thread_id"] == "other"
    assert health["thread_id"] == "pinned"


def test_missing_context_refuses_stale_transcription_and_scrubs_errors(pipeline, wav_bytes, asr):
    provider = FakeProvider()
    application = create_app(pipeline, follow_t3=True, t3_provider_factory=provider)
    with TestClient(application) as client:
        assert post_audio(client, wav_bytes).status_code == 200
        provider.fail = True
        failed = post_audio(client, wav_bytes)
        refresh = client.post("/context/refresh")
        health = client.get("/health").json()["context_metadata"]
    assert failed.status_code == refresh.status_code == 503
    assert "private-message" not in failed.text + refresh.text + json.dumps(health)
    assert health["status"] == "unavailable"
    assert health["thread_id"] is None
    assert len(asr.calls) == 1


def test_explicit_thread_mismatch_is_rejected(pipeline):
    provider = lambda **kwargs: SimpleNamespace(
        snapshot=lambda: {"thread_id": "wrong", "context": ContextBundle()}
    )
    with pytest.raises(ComponentUnavailable):
        LiveT3Context(thread_id="wanted", provider_factory=provider).prepare(pipeline)


def test_extra_context_is_additive_and_terms_are_deduplicated(pipeline):
    provider = FakeProvider()
    calls = []
    pipeline.collector = lambda **kwargs: (
        calls.append(kwargs)
        or ContextBundle(terms=[Term("AuthProvider", weight=2), Term("useEffect")], summary="extra")
    )
    bundle, metadata = LiveT3Context(thread_id="exact", provider_factory=provider).prepare(
        pipeline, repo="explicit-repo", markdown=["plan.md"], refresh=True
    )
    assert [term.text for term in bundle.terms] == ["AuthProvider", "useEffect"]
    assert bundle.terms[0].weight == 2
    assert metadata["term_count"] == 2
    assert calls == [{"repo": "explicit-repo", "markdown": ["plan.md"], "chat": None}]


def test_context_refresh_endpoint_and_plain_response_metadata(pipeline, wav_bytes):
    provider = FakeProvider()
    with TestClient(
        create_app(pipeline, t3_thread="exact", t3_provider_factory=provider)
    ) as client:
        refreshed = client.post("/context/refresh").json()
        plain = post_audio(client, wav_bytes, "?output=plain")
        bad = client.post("/context/refresh?t3_thread=")
    assert refreshed["terms"] == 1
    assert refreshed["context_metadata"]["selection"] == "explicit_thread"
    assert "private-live" not in json.dumps(refreshed)
    assert plain.text == "rename use state"
    assert plain.headers["X-ContextVoice-T3-Selection"] == "explicit_thread"
    assert bad.status_code == 422


def test_default_app_does_not_import_or_read_t3(pipeline, wav_bytes):
    def forbidden(**kwargs):
        pytest.fail("T3 must stay opt-in")

    with TestClient(create_app(pipeline, t3_provider_factory=forbidden)) as client:
        assert post_audio(client, wav_bytes).status_code == 200
        assert client.get("/health").json()["context_metadata"]["source"] == "manual"


@pytest.mark.parametrize("command", ["serve", "desktop", "transcribe"])
def test_cli_has_t3_options(command):
    arguments = [command] + (["clip.wav"] if command == "transcribe" else [])
    args = build_parser().parse_args([*arguments, "--follow-t3", "--t3-thread", "exact"])
    assert args.follow_t3 and args.t3_thread == "exact"


def test_cli_live_json_uses_delayed_collector_and_redacts_chat(
    monkeypatch, pipeline, wav_bytes, tmp_path, capsys
):
    import contextvoice.app.pipeline as pipeline_module

    provider = FakeProvider()
    collector_module = ModuleType("contextvoice.context.t3")
    collector_module.T3ContextProvider = provider
    monkeypatch.setitem(sys.modules, "contextvoice.context.t3", collector_module)
    monkeypatch.setattr(pipeline_module, "create_pipeline", lambda options: pipeline)
    path = tmp_path / "clip.wav"
    path.write_bytes(wav_bytes)
    assert app(["transcribe", str(path), "--t3-thread", "exact", "--output", "json"]) == 0
    output = capsys.readouterr()
    payload = json.loads(output.out)
    assert payload["context_metadata"]["thread_id"] == "exact"
    assert provider.calls == ["exact"]
    assert "private-live" not in output.out + output.err
    assert "UI-active composer is not verified" in output.err


def test_remote_desktop_forwards_t3_flags_with_safe_audio_request(monkeypatch, audio):
    captured = {}

    def post(url, **kwargs):
        captured.update(kwargs)
        return httpx.Response(200, text="dictated", headers={"Content-Type": "text/plain"})

    monkeypatch.setattr(httpx, "post", post)
    transcribe = RemoteTranscriber("http://127.0.0.1:8765", t3_thread="exact")
    assert transcribe(audio, 16000) == "dictated"
    assert ("follow_t3", "true") in captured["params"]
    assert ("t3_thread", "exact") in captured["params"]
    assert captured["follow_redirects"] is False


def test_local_desktop_hotkey_refreshes_context_and_uses_safeguarded_paste(
    monkeypatch, pipeline, audio
):
    from contextvoice.app import desktop

    provider = FakeProvider()
    collector_module = ModuleType("contextvoice.context.t3")
    collector_module.T3ContextProvider = provider
    monkeypatch.setitem(sys.modules, "contextvoice.context.t3", collector_module)
    monkeypatch.setattr(desktop, "create_pipeline", lambda options: pipeline)
    monkeypatch.setattr(desktop, "windows_modifiers_released", lambda: True)
    target = desktop.FocusTarget(101, 202)
    copied, keys, controllers, contexts = [], [], [], []
    original_transcribe = pipeline.transcribe

    def transcribe(*args, **kwargs):
        contexts.append(kwargs["ctx"].terms[0].text)
        return original_transcribe(*args, **kwargs)

    pipeline.transcribe = transcribe
    original_controller = desktop.PushToTalk
    original_paster = desktop.ClipboardPaster

    def controller(*args, **kwargs):
        instance = original_controller(*args, foreground=lambda: target, **kwargs)
        controllers.append(instance)
        return instance

    monkeypatch.setattr(desktop, "PushToTalk", controller)
    monkeypatch.setattr(
        desktop,
        "ClipboardPaster",
        lambda **kwargs: original_paster(
            foreground=lambda: target,
            copy=copied.append,
            paste_keys=lambda: keys.append("ctrl+v"),
            **kwargs,
        ),
    )
    monkeypatch.setattr(
        desktop,
        "MicrophoneRecorder",
        lambda **kwargs: SimpleNamespace(
            start=lambda: None, stop=lambda: (audio, 16000), close=lambda: None
        ),
    )

    class Listener:
        def __init__(self, *, on_press, on_release):
            self.on_press, self.on_release = on_press, on_release

        def canonical(self, key):
            return key

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def join(self):
            for term in ("AuthProvider", "useEffect"):
                provider.term = term
                self.on_press("space")
                self.on_release("space")
                controllers[0].wait(5)

        def stop(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "pynput",
        SimpleNamespace(
            keyboard=SimpleNamespace(
                HotKey=SimpleNamespace(parse=lambda key: ["space"]), Listener=Listener
            )
        ),
    )
    desktop.run_desktop(t3_thread="exact", paste=True)
    assert contexts == ["AuthProvider", "useEffect"]
    assert provider.calls == ["exact"]
    assert provider.closed == 1
    assert copied == ["rename use state", "rename use state"]
    assert keys == ["ctrl+v", "ctrl+v"]
    assert controllers[0].state == "closed"


def test_cli_passes_t3_and_startup_flags_to_server_and_desktop(monkeypatch, pipeline):
    import uvicorn

    from contextvoice.app import desktop, server

    seen = []
    monkeypatch.setattr(server, "create_app", lambda **kwargs: seen.append(kwargs) or "application")
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(desktop, "run_desktop", lambda **kwargs: seen.append(kwargs))
    for command in ("serve", "desktop"):
        assert (
            app([command, "--follow-t3", "--t3-thread", "exact", "--warm-model", "--warmup"]) == 0
        )
    assert all(
        item["follow_t3"] and item["t3_thread"] == "exact" and item["warmup"] for item in seen
    )


@pytest.mark.parametrize("name", ["gemini", "gemini-audio", "openai-transcribe", "cloud"])
def test_server_gates_cloud_asr_before_factory(monkeypatch, name):
    import contextvoice.app.server as module

    monkeypatch.setattr(
        module, "create_pipeline", lambda options: pytest.fail("must not construct")
    )
    with pytest.raises(CloudNotAllowed, match="Cloud ASR"):
        create_app(options=PipelineOptions(asr=name))


def test_server_gates_injected_cloud_adapter(pipeline):
    pipeline.asr.requires_cloud = True
    with pytest.raises(CloudNotAllowed):
        create_app(pipeline)
    pipeline.options = replace(pipeline.options, allow_cloud=True)
    with TestClient(create_app(pipeline)) as client:
        assert client.get("/health").json()["local_only"] is False


def test_optional_server_warmup_runs_once_before_serving(monkeypatch, pipeline):
    calls = []
    pipeline.options = replace(pipeline.options, keep_model_loaded=True)
    monkeypatch.setattr(
        pipeline, "warmup", lambda: calls.append(threading.current_thread().name), raising=False
    )
    with TestClient(create_app(pipeline, warmup=True)) as client:
        assert len(calls) == 1
        assert calls[0].startswith("contextvoice-model")
        assert client.get("/health").status_code == 200
    assert len(calls) == 1


def test_server_warmup_requires_retained_model(pipeline):
    with pytest.raises(ValueError, match="--warm-model"):
        create_app(pipeline, warmup=True)
