"""Interactive reuse, invalidation and model-thread ownership without hardware."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import pytest

from contextvoice.app.context_cache import ContextCache
from contextvoice.app.pipeline import Pipeline, PipelineError, PipelineOptions, create_pipeline
from contextvoice.app.server import create_app
from contextvoice.app.worker import PipelineWorker
from contextvoice.types import ContextBundle, Term, Transcript


def test_precollection_reuse_expiry_refresh_and_mutation(asr, audio, tmp_path):
    calls = []
    clock = [0.0]

    def collect(**kwargs):
        calls.append(kwargs)
        return ContextBundle(terms=[Term("useState")])

    p = Pipeline(asr, collector=collect, use_gpu_lock=False)
    p.context_cache = ContextCache(30, clock=lambda: clock[0])
    assert p.prepare_context(repo=tmp_path)[1] == "miss"
    first = p.transcribe(audio, repo=tmp_path)
    first.context.terms[0].text = "poison"
    assert p.transcribe(audio, repo=tmp_path).context.terms[0].text == "useState"
    assert len(calls) == 1
    clock[0] = 30
    assert p.transcribe(audio, repo=tmp_path).stage_status["context"] == "miss"
    assert (
        p.transcribe(audio, repo=tmp_path, refresh_context=True).stage_status["context"]
        == "refresh"
    )
    p.clear_context()
    p.transcribe(audio, repo=tmp_path)
    assert len(calls) == 4


def test_explicit_files_git_head_index_and_cache_keys_invalidate(asr, tmp_path):
    calls = []
    p = Pipeline(
        asr, collector=lambda **kw: calls.append(kw) or ContextBundle(), use_gpu_lock=False
    )
    git = tmp_path / ".git"
    git.mkdir()
    head = git / "HEAD"
    head.write_text("initial")
    markdown = tmp_path / "context.md"
    markdown.write_text("initial")
    chat = tmp_path / "chat.json"
    chat.write_text("[]")
    inputs = {"repo": tmp_path, "markdown": [markdown], "chat": chat}
    assert p.prepare_context(**inputs)[1] == "miss"
    assert p.prepare_context(**inputs)[1] == "hit"
    for file in (markdown, chat, head, git / "index"):
        file.write_text("changed-longer-value")
        assert p.prepare_context(**inputs)[1] == "miss"
    markdown.unlink()
    assert p.prepare_context(**inputs)[1] == "miss"
    assert p.prepare_context(repo=tmp_path)[1] == "miss"
    assert len(calls) == 7


def test_nested_unstaged_edit_has_hard_age_bound_and_failed_refresh(asr, tmp_path):
    nested = tmp_path / "src"
    nested.mkdir()
    file = nested / "code.py"
    file.write_text("first")
    clock = [0.0]
    fail = [False]

    def collect(**kw):
        if fail[0]:
            raise ValueError("offline failure")
        return ContextBundle(summary=file.read_text())

    p = Pipeline(asr, collector=collect, use_gpu_lock=False)
    p.context_cache = ContextCache(2, clock=lambda: clock[0])
    assert p.prepare_context(repo=tmp_path)[0].summary == "first"
    file.write_text("second")
    assert p.prepare_context(repo=tmp_path)[0].summary == "first"
    clock[0] = 2
    assert p.prepare_context(repo=tmp_path)[0].summary == "second"
    fail[0] = True
    with pytest.raises(ValueError):
        p.prepare_context(repo=tmp_path, refresh=True)
    assert not p.context_cache.entries


def test_capacity_disable_and_collector_change(asr, tmp_path):
    p = Pipeline(asr, collector=lambda **kw: ContextBundle(), use_gpu_lock=False)
    p.context_cache = ContextCache(max_entries=2)
    for name in ("a", "b", "c"):
        p.prepare_context(repo=tmp_path / name)
    assert len(p.context_cache.entries) == 2
    assert p.prepare_context(repo=tmp_path / "a")[1] == "miss"
    p.collector = lambda **kw: ContextBundle(summary="new collector")
    assert p.prepare_context(repo=tmp_path / "a")[0].summary == "new collector"
    p.context_cache = ContextCache(0)
    assert p.prepare_context(repo=tmp_path)[1] == "miss"
    assert p.prepare_context(repo=tmp_path)[1] == "miss"
    assert not p.context_cache.entries
    for age in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ContextCache(age)


def test_auto_is_forwarded_to_cuda_default_constructor(monkeypatch, audio):
    import sys

    observed = []
    plugin = ModuleType("auto_regression_engine")

    class Engine:
        def __init__(self, device="cuda"):
            observed.append(device)

        def transcribe(self, audio, ctx):
            return Transcript("offline")

    plugin.Engine = Engine
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    p = create_pipeline(PipelineOptions(asr="auto_regression_engine:Engine", fusion="none"))
    p.use_gpu_lock = False
    p.transcribe(audio)
    p.close()
    assert observed == ["auto"]


def test_worker_construct_infer_and_close_share_thread_and_never_session(monkeypatch, audio):
    import sys

    events = []
    plugin = ModuleType("thread_owned_engine")

    class Engine:
        def __init__(self, device):
            events.append(("construct", threading.get_ident()))

        def transcribe(self, audio, ctx):
            events.append(("infer", threading.get_ident()))
            return Transcript("offline")

        def session(self):
            raise AssertionError("idle GPU sessions forbidden")

        def close(self):
            events.append(("close", threading.get_ident()))

    plugin.Engine = Engine
    monkeypatch.setitem(sys.modules, plugin.__name__, plugin)
    p = create_pipeline(
        PipelineOptions(asr="thread_owned_engine:Engine", device="cpu", fusion="none")
    )
    worker = PipelineWorker(p)
    with ThreadPoolExecutor(max_workers=2) as callers:
        futures = [callers.submit(worker.call, "transcribe", audio) for _ in range(2)]
        assert [f.result().text for f in futures] == ["offline", "offline"]
    worker.close()
    worker.close()
    assert [e[0] for e in events] == ["construct", "infer", "infer", "close"]
    assert len({e[1] for e in events}) == 1
    assert events[0][1] != threading.get_ident()
    with pytest.raises(PipelineError, match="closed"):
        worker.call("transcribe", audio)


def test_http_precollect_explicit_refresh_and_shutdown(pipeline, wav_bytes):
    from fastapi.testclient import TestClient

    calls = []
    pipeline.collector = lambda **kw: calls.append(kw) or ContextBundle(terms=[Term("one")])
    api = create_app(pipeline)
    with TestClient(api) as client:
        assert client.post("/context/refresh?repo=x").json() == {"status": "refresh", "terms": 1}
        headers = {"Content-Type": "audio/wav"}
        r = client.post("/transcribe?repo=x", content=wav_bytes, headers=headers)
        assert r.json()["stage_status"]["context"] == "hit"
        r = client.post(
            "/transcribe?repo=x&refresh_context=true", content=wav_bytes, headers=headers
        )
        assert r.json()["stage_status"]["context"] == "refresh"
        assert len(calls) == 2
    with pytest.raises(PipelineError, match="closed"):
        api.state.worker.call("transcribe", [])
