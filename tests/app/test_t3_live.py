"""Live T3 app wiring with fake snapshots; no access to the installed T3 app/data."""

import json
import sys
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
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


def wait_for(predicate, timeout=3):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    pytest.fail("Background context did not reach expected status")


def ready(client, query=""):
    wait_for(lambda: client.get("/context/status" + query).json()["context_metadata"]["prepared"])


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
        ready(client)
        first = post_audio(client, wav_bytes).json()
        provider.thread = "recent-2"
        provider.term = "useEffect"
        assert client.post("/context/refresh").status_code == 202
        wait_for(
            lambda: client.get("/health").json()["context_metadata"].get("thread_id") == "recent-2"
        )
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
        ready(client)
        pinned = post_audio(client, wav_bytes).json()["context_metadata"]
        client.post("/context/refresh?t3_thread=other")
        ready(client, "?t3_thread=other")
        other = post_audio(client, wav_bytes, "?t3_thread=other").json()["context_metadata"]
        assert post_audio(client, wav_bytes, "?follow_t3=false").status_code == 200
        health = client.get("/health").json()["context_metadata"]
    assert provider.calls == ["pinned", "other"]
    assert pinned["selection"] == other["selection"] == "explicit_thread"
    assert other["thread_id"] == "other"
    assert health["thread_id"] == "pinned"


def test_missing_context_refuses_stale_transcription_and_scrubs_errors(pipeline, wav_bytes, asr):
    provider = FakeProvider()
    application = create_app(
        pipeline,
        follow_t3=True,
        t3_provider_factory=provider,
        t3_context_max_age=0.15,
        t3_context_refresh_interval=100,
    )
    with TestClient(application) as client:
        ready(client)
        assert post_audio(client, wav_bytes).status_code == 200
        provider.fail = True
        assert client.post("/context/refresh").status_code == 202
        wait_for(
            lambda: (
                client.get("/health").json()["context_metadata"]["refresh_status"] == "unavailable"
            )
        )
        wait_for(lambda: not client.get("/health").json()["context_metadata"]["prepared"])
        started = time.perf_counter()
        failed = post_audio(client, wav_bytes)
        assert time.perf_counter() - started < 0.5
        health = client.get("/health").json()["context_metadata"]
    assert failed.status_code == 503
    assert "private-message" not in failed.text + json.dumps(health)
    assert health["status"] == "stale" and health["age_seconds"] > 0.15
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
    assert calls == [
        {
            "repo": "explicit-repo",
            "markdown": ["plan.md"],
            "chat": None,
            "context_revision": ("t3-project", "exact", "explicit-repo"),
            "context_files": [str(Path("explicit-repo") / "src/auth.py")],
        }
    ]


def test_context_refresh_endpoint_and_plain_response_metadata(pipeline, wav_bytes):
    provider = FakeProvider()
    with TestClient(
        create_app(pipeline, t3_thread="exact", t3_provider_factory=provider)
    ) as client:
        refreshed = client.post("/context/refresh").json()
        ready(client)
        plain = post_audio(client, wav_bytes, "?output=plain")
        bad = client.post("/context/refresh?t3_thread=")
    assert refreshed["status"] == "accepted"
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
    assert args.context_ranking == "none" and args.context_top_k == 64
    assert args.decision == "none" and args.decision_model is None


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
    transcribe = RemoteTranscriber(
        "http://127.0.0.1:8765", t3_thread="exact", context_ranking="lexical", context_top_k=12
    )
    assert transcribe(audio, 16000) == "dictated"
    assert ("follow_t3", "true") in captured["params"]
    assert ("t3_thread", "exact") in captured["params"]
    assert ("context_ranking", "lexical") in captured["params"]
    assert ("context_top_k", "12") in captured["params"]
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
                time.sleep(0.03)
                wait_for(lambda: bool(provider.calls))
                # The listener runs before cold preparation completes. Wait for readiness
                # in this fake user flow; production press itself never waits.
                wait_for(lambda: controllers[0].press())
                controllers[0].release()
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
    desktop.run_desktop(t3_thread="exact", paste=True, t3_context_refresh_interval=0.01)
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


def test_automatic_live_repo_is_cached_and_explicit_repo_overrides(pipeline):
    provider = FakeProvider()
    calls = []
    pipeline.collector = lambda **kwargs: (
        calls.append(kwargs) or ContextBundle(terms=[Term("ProjectOnly")])
    )
    live = LiveT3Context(follow_t3=True, provider_factory=provider)
    for _ in range(2):
        bundle, _ = live.prepare(pipeline)
        assert {term.text for term in bundle.terms} == {"AuthProvider", "ProjectOnly"}
    assert len(calls) == 1
    assert calls[0]["repo"] == "D:/projects/current-worktree"
    live.prepare(pipeline, repo="explicit-repo")
    assert calls[-1]["repo"] == "explicit-repo"
    live.close()
    assert provider.closed == 1


class FakeRanker:
    def __init__(self):
        self.constructed = []
        self.calls = []
        self.last_stats = SimpleNamespace(backend="lexical", fallback_reason=None)

    def __call__(self, **kwargs):
        self.constructed.append(kwargs)
        return self

    def rank_context(self, ctx, **kwargs):
        self.calls.append((ctx, kwargs))
        return ContextBundle(
            terms=ctx.terms[: kwargs["top_k"]], snippets=ctx.snippets, summary=ctx.summary
        )


def test_ranking_uses_union_and_prior_messages_and_is_delayed_cpu_service(pipeline):
    provider, ranker = FakeProvider(), FakeRanker()
    provider.snapshot_original = provider.snapshot

    def snapshot():
        result = provider.snapshot_original()
        result.messages = [SimpleNamespace(role="user", text="recent useEffect discussion")]
        result.revision = "stable-content-revision"
        return result

    provider.snapshot = snapshot
    pipeline.collector = lambda **kwargs: ContextBundle(terms=[Term("ProjectOnly")])
    live = LiveT3Context(
        thread_id="exact",
        provider_factory=provider,
        context_ranking="embedding",
        context_top_k=1,
        ranker_factory=ranker,
    )
    assert provider.calls == ranker.constructed == []
    for _ in range(2):
        bundle, metadata = live.prepare(pipeline)
        assert len(bundle.terms) == 1
    assert ranker.constructed == [{"backend": "embedding", "device": "cpu"}]
    assert [term.text for term in ranker.calls[0][0].terms] == ["AuthProvider", "ProjectOnly"]
    assert ranker.calls[0][1] == {
        "query": "",
        "top_k": 1,
        "recent_messages": ["recent useEffect discussion"],
        "recent_files": ["src/auth.py"],
    }
    assert metadata["ranking"] == "embedding"
    assert metadata["ranking_backend"] == "lexical"
    assert metadata["candidate_term_count"] == 2 and metadata["term_count"] == 1
    assert metadata["revision"] == "stable-content-revision"
    assert "recent useEffect discussion" not in json.dumps(metadata)
    live.close()


def test_default_ranking_none_never_constructs_ranker_or_truncates(pipeline):
    provider = FakeProvider()
    pipeline.collector = lambda **kwargs: ContextBundle(terms=[Term("ProjectOnly")])
    live = LiveT3Context(
        thread_id="exact",
        provider_factory=provider,
        context_top_k=0,
        ranker_factory=lambda **kwargs: pytest.fail("ranking opt-in required"),
    )
    bundle, metadata = live.prepare(pipeline)
    assert len(bundle.terms) == 2
    assert metadata["ranking"] == "none"
    live.close()


def test_http_ranker_shared_across_thread_overrides_and_request_top_k(pipeline, wav_bytes):
    providers, ranker = [], FakeRanker()

    def factory(**kwargs):
        provider = FakeProvider()
        providers.append(provider)
        return provider(**kwargs)

    with TestClient(
        create_app(
            pipeline,
            follow_t3=True,
            context_ranking="lexical",
            context_top_k=1,
            t3_provider_factory=factory,
            context_ranker_factory=ranker,
        )
    ) as client:
        for thread in ("a", "a", "b", "b"):
            client.post(f"/context/refresh?t3_thread={thread}")
            ready(client, f"?t3_thread={thread}")
            assert post_audio(client, wav_bytes, f"?t3_thread={thread}").status_code == 200
        client.post("/context/refresh?t3_thread=a&context_top_k=0")
        ready(client, "?t3_thread=a&context_top_k=0")
        zero = post_audio(client, wav_bytes, "?t3_thread=a&context_top_k=0").json()
        invalid = post_audio(client, wav_bytes, "?context_ranking=unknown")
        negative = post_audio(client, wav_bytes, "?context_top_k=-1")
    assert ranker.constructed == [{"backend": "lexical", "device": "cpu"}]
    assert zero["context_metadata"]["term_count"] == 0
    assert invalid.status_code == negative.status_code == 422
    assert all(provider.closed == 1 for provider in providers)


def test_repo_collection_runs_on_model_owner_when_live_server_is_used(pipeline, wav_bytes):
    calls = []
    pipeline.collector = lambda **kwargs: (
        calls.append(threading.current_thread().name) or ContextBundle()
    )
    with TestClient(
        create_app(pipeline, follow_t3=True, t3_provider_factory=FakeProvider())
    ) as client:
        ready(client)
        assert post_audio(client, wav_bytes).status_code == 200
    assert len(calls) == 1 and calls[0].startswith("contextvoice-model")


def test_cli_forwards_decision_policy_and_artifact_to_updated_options(monkeypatch):
    import uvicorn

    import contextvoice.app.pipeline as pipeline_module
    from contextvoice.app import server

    @dataclass(frozen=True)
    class UpdatedOptions(PipelineOptions):
        decision: str = "none"
        decision_model: str | None = None

        def validate(self):
            pass  # This fixture verifies CLI wiring, independent of artifact validation.

    seen = []
    monkeypatch.setattr(pipeline_module, "PipelineOptions", UpdatedOptions)
    monkeypatch.setattr(
        server, "create_app", lambda **kwargs: seen.append(kwargs["options"]) or "app"
    )
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    assert app(["serve", "--decision", "trained", "--decision-model", "D:/model.json"]) == 0
    assert seen[0].decision == "trained" and seen[0].decision_model == "D:/model.json"


def test_cli_refuses_cloud_llm_decision_before_component_calls(monkeypatch, capsys):
    import contextvoice.app.pipeline as pipeline_module

    @dataclass(frozen=True)
    class UpdatedOptions(PipelineOptions):
        decision: str = "none"
        decision_model: str | None = None

        def validate(self):
            pass

    monkeypatch.setattr(pipeline_module, "PipelineOptions", UpdatedOptions)
    monkeypatch.setattr(
        pipeline_module, "create_pipeline", lambda options: pytest.fail("must not construct")
    )
    assert app(["transcribe", "unused.wav", "--decision", "llm", "--model", "cloud/model"]) == 2
    assert "--allow-cloud" in capsys.readouterr().err


class BlockingProvider(FakeProvider):
    def __init__(self, *, block_on=1):
        super().__init__()
        self.block_on = block_on
        self.snapshots = 0
        self.entered, self.release = threading.Event(), threading.Event()

    def snapshot(self):
        self.snapshots += 1
        if self.snapshots == self.block_on:
            self.entered.set()
            assert self.release.wait(5), "Test failed to release collector"
        return super().snapshot()

    def close(self):
        self.release.set()
        super().close()


def test_stalled_cold_collector_refuses_immediately_and_health_stays_available(
    pipeline, wav_bytes, asr
):
    provider = BlockingProvider()
    application = create_app(pipeline, t3_thread="exact", t3_provider_factory=provider)
    with TestClient(application) as client:
        assert provider.entered.wait(2)
        started = time.perf_counter()
        failed = post_audio(client, wav_bytes)
        health = client.get("/health").json()["context_metadata"]
        assert time.perf_counter() - started < 0.5
        assert failed.status_code == 503 and "background" in failed.text
        assert health["status"] == "not_ready" and health["preparing"]
        assert not asr.calls
        # Exiting cancels/drains the provider; no source data or model is touched.
    assert provider.closed == 1 and provider.snapshots == 1
    assert not application.state.prepared_t3_context._thread.is_alive()


def test_stalled_refresh_does_not_stall_valid_cached_transcription(pipeline, wav_bytes, asr):
    provider = BlockingProvider(block_on=2)
    application = create_app(
        pipeline, t3_thread="exact", t3_provider_factory=provider, t3_context_refresh_interval=100
    )
    with TestClient(application) as client:
        ready(client)
        refreshed = client.post("/context/refresh")
        assert refreshed.status_code == 202
        assert provider.entered.wait(2)
        started = time.perf_counter()
        for _ in range(5):
            response = post_audio(client, wav_bytes, "?refresh_context=true")
            assert response.status_code == 200
            metadata = response.json()["context_metadata"]
            assert metadata["status"] == "ready" and metadata["preparing"]
            assert metadata["age_seconds"] <= metadata["max_age_seconds"]
        assert time.perf_counter() - started < 1
        assert provider.snapshots == 2 and provider.calls == ["exact"]
        assert len(asr.calls) == 5
    assert provider.closed == 1


def test_prepared_copy_is_isolated_and_explicit_sources_do_not_cross_cache_keys(
    pipeline, wav_bytes
):
    providers = []

    def factory(**kwargs):
        provider = FakeProvider()
        providers.append(provider)
        return provider(**kwargs)

    pipeline.collector = lambda repo=None, **kwargs: ContextBundle(terms=[Term(repo or "project")])
    application = create_app(pipeline, t3_provider_factory=factory, t3_context_refresh_interval=100)
    prepared = application.state.prepared_t3_context
    with TestClient(application) as client:
        query = "?t3_thread=a&repo=repoA"
        client.post("/context/refresh" + query)
        ready(client, query)
        key = prepared.key(thread="a", repo="repoA")
        bundle, _ = prepared.consume(key)
        bundle.terms.clear()
        assert len(prepared.consume(key)[0].terms) == 2
        assert post_audio(client, wav_bytes, "?t3_thread=b&repo=repoA").status_code == 503
        assert post_audio(client, wav_bytes, "?t3_thread=a&repo=repoB").status_code == 503
        assert post_audio(client, wav_bytes, query).json()["context_metadata"]["thread_id"] == "a"
        client.post("/context/refresh?t3_thread=a&repo=repoB")
        ready(client, "?t3_thread=a&repo=repoB")
        assert len([p for p in providers if p.requested == "a"]) == 1
    assert all(p.closed == 1 for p in providers)


def test_pending_jobs_and_retained_providers_are_bounded(pipeline):
    providers = []

    def factory(**kwargs):
        provider = BlockingProvider() if not providers else FakeProvider()
        providers.append(provider)
        return provider(**kwargs)

    application = create_app(
        pipeline, t3_thread="first", t3_provider_factory=factory, t3_context_refresh_interval=100
    )
    prepared = application.state.prepared_t3_context
    with TestClient(application) as client:
        wait_for(lambda: bool(providers))
        assert providers[0].entered.wait(2)
        for number in range(25):
            assert client.post(f"/context/refresh?t3_thread=thread{number}").status_code == 202
        assert len(prepared._entries) == 8 and len(providers) == 1
        providers[0].release.set()
        ready(client, "?t3_thread=thread24")
        assert len(prepared._contexts) == 8
        assert len(providers) == 9  # One in-flight + eight queued; no hidden executor backlog.
        assert providers[0].closed == 1
    assert all(p.closed == 1 for p in providers)


def test_context_session_priority_expiry_and_override_rejection(pipeline, wav_bytes, asr):
    class Sessions:
        def get(self, session_id):
            if session_id != "valid":
                raise ComponentUnavailable("Context session missing or expired; register again")
            return ContextBundle(terms=[Term("ComposerTerm")]), {
                "selection": "composer_supplied",
                "thread_id": "composer-thread",
                "revision": "composer-revision",
                "age_seconds": 0,
                "term_count": 1,
            }

    # A default live selection is deliberately cold/stalled; session transcription
    # must still succeed without collecting/preparing/ranking that default context.
    provider = BlockingProvider()
    application = create_app(
        pipeline, follow_t3=True, t3_provider_factory=provider, context_session_store=Sessions()
    )
    with TestClient(application) as client:
        assert provider.entered.wait(2)
        successful = post_audio(client, wav_bytes, "?context_session=valid").json()
        assert successful["context_metadata"]["source"] == "context_session"
        assert successful["context_metadata"]["selection"] == "composer_supplied"
        assert successful["context_metadata"]["ui_active_verified"] is False
        assert successful["context"] == {"terms": [], "snippets": [], "summary": ""}
        for query in (
            "&t3_thread=other",
            "&follow_t3=false",
            "&repo=other",
            "&markdown=plan.md",
            "&chat=other",
            "&context_ranking=lexical",
            "&context_top_k=1",
            "&refresh_context=true",
        ):
            assert (
                post_audio(client, wav_bytes, "?context_session=valid" + query).status_code == 422
            )
        assert post_audio(client, wav_bytes, "?context_session=").status_code == 422
        assert post_audio(client, wav_bytes, "?context_session=expired").status_code == 503
        assert len(asr.calls) == 1


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf"), True])
def test_freshness_configuration_is_bounded(pipeline, value):
    with pytest.raises(ValueError, match="finite positive"):
        create_app(pipeline, t3_context_max_age=value)


def test_actual_context_session_route_registers_transcribes_and_closes(pipeline, wav_bytes, asr):
    session_module = pytest.importorskip("contextvoice.app.context_session")
    now = [0.0]
    store = session_module.ContextSessionStore(clock=lambda: now[0], ttl_seconds=1)

    def forbidden(**kwargs):
        pytest.fail("Composer session flow must not copy T3 state")

    application = create_app(
        pipeline, token="test-token", context_session_store=store, t3_provider_factory=forbidden
    )
    authorization = {"Authorization": "Bearer test-token"}
    with TestClient(application, headers=authorization) as client:
        assert client.get("/health").json()["context_sessions_available"]
        payload = {
            "thread_id": "composer-thread",
            "project_path": "D:/repo",
            "messages": [{"role": "user", "text": "Rename useState in private-live discussion"}],
            "touched_files": ["src/Composer.tsx"],
        }
        forbidden_origin = client.post(
            "/context/session", json=payload, headers={"Origin": "https://untrusted.example"}
        )
        assert forbidden_origin.status_code == 403
        unauthorized = client.post(
            "/context/session", json=payload, headers={"Authorization": "Bearer wrong-token"}
        )
        assert unauthorized.status_code == 401
        registered = client.post("/context/session", json=payload)
        assert registered.status_code == 201
        session_id = registered.json()["context_session_id"]
        response = post_audio(client, wav_bytes, f"?context_session={session_id}")
        assert response.status_code == 200
        metadata = response.json()["context_metadata"]
        assert metadata["thread_id"] == "composer-thread"
        assert metadata["selection"] == "composer_supplied" and not metadata["ui_active_verified"]
        assert "private-live" not in registered.text + response.text
        now[0] = 2.0
        assert post_audio(client, wav_bytes, f"?context_session={session_id}").status_code == 503
        assert len(asr.calls) == 1
        latest = client.post("/context/session", json=payload).json()["context_session_id"]
    with pytest.raises(ComponentUnavailable):
        store.get(latest)
