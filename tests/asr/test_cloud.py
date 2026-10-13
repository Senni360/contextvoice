"""Offline cloud boundary, audio transport and accounting contracts."""

import base64
import io
import json
import wave
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from contextvoice.asr import cloud
from contextvoice.types import ContextBundle, Term


@pytest.fixture
def audio():
    return np.array([-1, -0.25, 0, 0.25, 1], dtype=np.float32)


@pytest.mark.parametrize("engine", [cloud.OpenAITranscribeEngine, cloud.GeminiAudioEngine])
def test_disabled_before_any_secret_or_transport(engine, monkeypatch):
    monkeypatch.setattr(cloud, "secret", lambda *_: pytest.fail("secret read without opt-in"))
    with pytest.raises(cloud.CloudASRDisabled, match="allow_cloud=True"):
        engine()
    with pytest.raises(cloud.CloudASRDisabled):
        engine(allow_cloud="true")


@pytest.mark.parametrize("engine", [cloud.OpenAITranscribeEngine, cloud.GeminiAudioEngine])
def test_empty_audio_and_revoked_gate(engine, monkeypatch):
    monkeypatch.setattr(cloud, "secret", lambda *_: pytest.fail("empty audio reads a key"))
    adapter = engine(allow_cloud=True)
    assert adapter.transcribe(np.array([], dtype=np.float32)).text == ""
    adapter.allow_cloud = False
    with pytest.raises(cloud.CloudASRDisabled):
        adapter.transcribe(np.ones(4, dtype=np.float32))


@pytest.mark.parametrize("bad", [np.array([np.nan]), np.zeros((2, 2)), np.array([1])])
def test_audio_rejected_before_transport(bad):
    adapter = cloud.GeminiAudioEngine(
        allow_cloud=True, chat_fn=lambda *_a, **_k: pytest.fail("invalid audio sent")
    )
    with pytest.raises(ValueError):
        adapter.transcribe(bad)


def test_duration_bound():
    adapter = cloud.GeminiAudioEngine(
        allow_cloud=True,
        max_audio_seconds=0.001,
        chat_fn=lambda *_a, **_k: pytest.fail("oversize audio sent"),
    )
    with pytest.raises(ValueError, match="duration"):
        adapter.transcribe(np.zeros(17, dtype=np.float32))


def test_openai_missing_key_skips(audio, monkeypatch):
    monkeypatch.setattr(cloud, "secret", lambda *_: None)
    adapter = cloud.OpenAITranscribeEngine(
        allow_cloud=True, post_fn=lambda *_a, **_k: pytest.fail("missing key sent")
    )
    with pytest.raises(cloud.CloudASRError, match="skipped"):
        adapter.transcribe(audio)


@pytest.mark.parametrize("model,keywords", [("gpt-transcribe", True), ("gpt-4o-transcribe", False)])
def test_openai_real_multipart_shape(audio, monkeypatch, model, keywords):
    monkeypatch.setattr(cloud, "secret", lambda *_: "offline-test-key")
    calls = []

    def post(url, **kwargs):
        # Build an actual httpx multipart body to catch invalid repeated-field encoding.
        request = httpx.Request("POST", url, **{k: v for k, v in kwargs.items() if k != "timeout"})
        body = request.read()
        calls.append(body)
        assert b'name="file"; filename="speech.wav"' in body
        assert (b'name="keywords[]"' in body) is keywords
        assert b"useState" in body
        assert b"secret-snippet" not in body and b"private-source" not in body
        return httpx.Response(
            200, json={"text": " useState ", "usage": {"seconds": 0.01}}, request=request
        )

    ctx = ContextBundle(
        terms=[Term("useState", source="private-source")], snippets=["secret-snippet"]
    )
    adapter = cloud.OpenAITranscribeEngine(model, allow_cloud=True, post_fn=post)
    result = adapter.transcribe(audio, ctx)
    assert len(calls) == 1 and result.text == "useState"
    assert result.words == [] and result.nbest == [] and result.latency_ms > 0
    assert adapter.last_usage == {"seconds": 0.01} and adapter.last_cost_usd is None


def test_gemini_wav_context_and_shared_budget(audio):
    calls = []

    def chat(messages, model, **kwargs):
        calls.append(kwargs)
        assert model == cloud.DEFAULT_GEMINI_MODEL
        assert kwargs["tag"] == "s2-cloud" and kwargs["budget_usd"] == 4
        assert kwargs["reasoning"] == {"effort": "low"}
        parts = messages[1]["content"]
        ctx = json.loads(parts[0]["text"].split("\n", 1)[1])
        assert ctx == {"summary": "work on state", "keywords": ["useState"]}
        raw = base64.b64decode(parts[1]["input_audio"]["data"], validate=True)
        with wave.open(io.BytesIO(raw)) as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
            assert wav.getnframes() == len(audio)
            assert np.frombuffer(wav.readframes(5), dtype="<i2").tolist() == [
                -32768,
                -8192,
                0,
                8192,
                32767,
            ]
        return SimpleNamespace(text=" useState ", cost_usd=0.002, usage={"cost": 0.002})

    ctx = ContextBundle(terms=[Term("useState"), Term("omit", weight=0.5)], summary="work on state")
    adapter = cloud.GeminiAudioEngine(allow_cloud=True, chat_fn=chat, max_context_terms=1)
    result = adapter.transcribe(audio, ctx)
    assert result.text == "useState" and result.words == [] and len(calls) == 1
    assert adapter.last_cost_usd == 0.002


def test_gemini_uses_shared_client_by_default(audio, monkeypatch):
    from contextvoice import llm

    seen = []
    monkeypatch.setattr(
        llm,
        "chat",
        lambda *_a, **kw: seen.append(kw) or SimpleNamespace(text="hello", cost_usd=0, usage={}),
    )
    assert cloud.GeminiAudioEngine(allow_cloud=True).transcribe(audio).text == "hello"
    assert seen[0]["tag"] == cloud.CLOUD_SPEND_TAG


def test_budget_exceeded_propagates_and_no_retry(audio):
    from contextvoice.llm import BudgetExceeded

    calls = []

    def chat(*args, **kwargs):
        calls.append(1)
        raise BudgetExceeded("cap reached")

    with pytest.raises(BudgetExceeded):
        cloud.GeminiAudioEngine(allow_cloud=True, chat_fn=chat).transcribe(audio)
    assert calls == [1]


def test_errors_do_not_expose_provider_payload(audio, monkeypatch):
    monkeypatch.setattr(cloud, "secret", lambda *_: "offline-key")

    def bad(*args, **kwargs):
        raise RuntimeError("private transcript and key")

    for adapter in [
        cloud.OpenAITranscribeEngine(allow_cloud=True, post_fn=bad),
        cloud.GeminiAudioEngine(allow_cloud=True, chat_fn=bad),
    ]:
        with pytest.raises(cloud.CloudASRError) as exc:
            adapter.transcribe(audio)
        assert "private transcript" not in str(exc.value)


def test_partial_gemini_response_discarded(audio):
    adapter = cloud.GeminiAudioEngine(
        allow_cloud=True,
        chat_fn=lambda *_a, **_k: SimpleNamespace(text="partial", finish_reason="length"),
    )
    with pytest.raises(cloud.CloudASRError, match="incomplete"):
        adapter.transcribe(audio)


def test_timeout_is_safe_and_not_retried(audio):
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise httpx.ReadTimeout("private provider request")

    adapter = cloud.GeminiAudioEngine(allow_cloud=True, chat_fn=timeout)
    with pytest.raises(cloud.CloudASRTimeout, match="may still be billed"):
        adapter.transcribe(audio)
    assert calls == [1]


def test_context_bounds_keep_complete_terms():
    ctx = ContextBundle(
        summary="x" * 800, terms=[Term("t" * 161), Term("useState"), Term("useState")]
    )
    assert cloud._context(ctx, 48) == {"summary": "x" * 500, "keywords": ["useState"]}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"budget_usd": 4.01},
        {"max_tokens": True},
        {"max_context_terms": -1},
        {"max_audio_seconds": 121},
        {"timeout": float("nan")},
        {"model": "ollama/foo"},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        cloud.GeminiAudioEngine(allow_cloud=True, **kwargs)


@pytest.mark.parametrize("fail_local", [False, True])
def test_benchmark_interchange_and_failure_denominators(tmp_path, monkeypatch, fail_local):
    import runpy
    from pathlib import Path

    import soundfile as sf

    from contextvoice import llm
    from contextvoice.types import Transcript

    module = runpy.run_path(str(Path(__file__).parents[2] / "scripts/asr_cloud_benchmark.py"))
    main = module["main"]
    manifest = tmp_path / "manifest.jsonl"
    sf.write(tmp_path / "speech.wav", np.zeros(160, dtype=np.float32), 16000)
    manifest.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": name,
                    "audio": "speech.wav",
                    "text": "Python works",
                    "target_terms": ["Python"],
                }
            )
            for name in ("one", "two")
        )
        + "\n"
    )

    class Fake:
        last_cost_usd = 0.001

        def __init__(self, *args, **kwargs):
            self.n = 0

        def transcribe(self, *args):
            self.n += 1
            if self.n == 2:
                raise llm.BudgetExceeded("private provider payload")
            return Transcript("Python works", engine="fake", latency_ms=1)

    monkeypatch.setitem(main.__globals__, "GeminiAudioEngine", Fake)
    if fail_local:
        from contextlib import contextmanager

        class UnavailableLocal:
            def __init__(self, **kwargs):
                pass

            @contextmanager
            def session(self):
                raise TimeoutError("GPU busy")
                yield  # pragma: no cover

            def close(self):
                pass

        monkeypatch.setitem(main.__globals__, "WhisperEngine", UnavailableLocal)
    monkeypatch.setattr(llm, "spent_usd", lambda: 0)
    out = tmp_path / "run"
    args = ["--manifest", str(manifest), "--out", str(out), "--allow-cloud"]
    args += ["--compare-local-hints"] if fail_local else ["--cloud-only"]
    assert main(args) == 1
    rows = [json.loads(line) for line in (out / "hypotheses.jsonl").read_text().splitlines()]
    assert rows[0]["schema"] == "contextvoice.sprint2.hypothesis.v1"
    assert rows[1]["status"] == "error" and rows[1]["heard_text"] is None
    assert "private provider payload" not in (out / "hypotheses.jsonl").read_text()
    result = json.loads((out / "summary.json").read_text())["results"][cloud.DEFAULT_GEMINI_MODEL]
    assert result["target_hits"] == 1 and result["target_count"] == 2
    assert result["word_errors"] == 2 and result["reference_words"] == 4
    assert result["term_fa"] is None and result["latency_n"] == 1
    if fail_local:
        report = json.loads((out / "summary.json").read_text())
        for backend in ("whisper", "whisper-context"):
            assert report["results"][backend]["failures"] == 2
            assert report["results"][backend]["target_count"] == 2
            assert report["results"][backend]["latency_n"] == 0
    with pytest.raises(SystemExit) as exc:
        main(["--manifest", str(manifest), "--out", str(tmp_path / "new")])
    assert exc.value.code == 2


@pytest.mark.parametrize("invalid", [None, "dataset", "hash", "duplicate", "split_id"])
def test_hard_runner_frozen_selection_contract(tmp_path, monkeypatch, invalid):
    import hashlib
    import runpy
    from pathlib import Path

    import soundfile as sf

    from contextvoice.types import Transcript

    main = runpy.run_path(str(Path(__file__).parents[2] / "scripts/asr_cloud_s2.py"))["main"]
    manifest = tmp_path / "manifest.jsonl"
    records = [
        {
            "id": uid,
            "audio": "speech.wav",
            "text": "Python works",
            "target_terms": ["Python"],
            "source": "public-test-source",
            "split": "dev" if uid == "dev" else "test",
        }
        for uid in ("one", "two", "three", "dev")
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    sf.write(tmp_path / "speech.wav", np.zeros(160, dtype=np.float32), 16000)
    inventory = tmp_path / "fa.jsonl"
    inventory.write_text(
        "".join(
            json.dumps({"id": row["id"], "context_terms": ["Python"]}) + "\n" for row in records
        ),
        encoding="utf-8",
    )
    assignment = tmp_path / "assignment.json"
    assignment.write_text("{}", encoding="utf-8")
    selection = {
        "dataset": "hard-human",
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "split": "test",
        "ids": ["three", "one"],
    }
    if invalid == "dataset":
        selection["dataset"] = "hard-v003"
    elif invalid == "hash":
        selection["manifest_sha256"] = "stale"
    elif invalid == "duplicate":
        selection["ids"] = ["one", "one"]
    elif invalid == "split_id":
        selection["ids"] = ["dev"]
    selector = tmp_path / "selection.json"
    selector.write_text(json.dumps(selection), encoding="utf-8")
    calls = []

    class FakeCloud:
        max_audio_seconds = 120
        last_cost_usd = 0

        def __init__(self, *args, **kwargs):
            pass

        def transcribe(self, audio, ctx):
            calls.append(1)
            return Transcript("Python works", engine="gemini-audio")

    monkeypatch.setitem(main.__globals__, "GeminiAudioEngine", FakeCloud)
    monkeypatch.setitem(main.__globals__, "spend_snapshot", lambda: {})
    out = tmp_path / "out"
    args = [
        "--manifest",
        str(manifest),
        "--dataset",
        "hard-human",
        "--selection",
        str(selector),
        "--source-assignment",
        str(assignment),
        "--fa-inventory",
        str(inventory),
        "--split",
        "test",
        "--out",
        str(out),
        "--allow-cloud",
    ]
    if invalid:
        with pytest.raises(SystemExit) as exc:
            main(args)
        assert exc.value.code == 2 and calls == [] and not out.exists()
    else:
        assert main(args) == 0 and calls == [1, 1]
        rows = [json.loads(line) for line in (out / "hypotheses.jsonl").read_text().splitlines()]
        assert [row["id"] for row in rows] == ["three", "one"]
        for row in rows:
            assert row["dataset"] == "hard-human" and row["backend"] == "google/gemini-3.8-flash"
            assert row["reference"] == "Python works" and row["split"] == "test"
            assert row["source"] == "public-test-source" and row["target_terms"] == ["Python"]
            assert len(row["audio_sha256"]) == 64 and row["transcript"]["words"] == []
