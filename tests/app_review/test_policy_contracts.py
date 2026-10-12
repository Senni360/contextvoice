"""Public policy, decoder evidence and evaluator inputs without model calls."""

import importlib.util
import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from contextvoice.types import (
    Candidate,
    ContextBundle,
    Phone,
    PhoneSeq,
    RichTranscript,
    Span,
    Term,
    Transcript,
)


@pytest.mark.parametrize(
    "hints,supported,status",
    [(False, True, "disabled"), (True, True, "enabled"), (True, False, "unsupported")],
)
def test_hints_health_request_override_cache_and_fusion_context(
    app_under_review, wav_bytes, hints, supported, status
):
    module = app_under_review.pipeline
    asr_inputs, fusion_inputs, collections = [], [], []

    class Engine:
        supports_context = supported

        def transcribe(self, audio, ctx):
            asr_inputs.append(ctx)
            return Transcript("use state")

    def collect(**kwargs):
        collections.append(kwargs)
        return ContextBundle([Term("useState", ["use state"])], summary="project only")

    def fuse(transcript, phones, ctx):
        fusion_inputs.append(ctx)
        return RichTranscript(
            [Span(transcript.text, 0, 1, [Candidate(transcript.text, 1)])], transcript
        )

    options = module.PipelineOptions(device="cpu", asr_hints=hints)
    p = module.Pipeline(
        Engine(), collector=collect, fusion=fuse, options=options, use_gpu_lock=False
    )
    with TestClient(app_under_review.server.create_app(p)) as client:
        health = client.get("/health").json()
        assert health["local_only"] is True
        assert health["engines"]["asr_hints"] is hints
        assert health["engines"]["fusion_mode"] == "conservative"
        headers = {"Content-Type": "audio/wav"}
        responses = [
            client.post(
                "/transcribe?repo=fixture&asr_hints=true&allow_cloud=true&model=cloud/model",
                content=wav_bytes,
                headers=headers,
            )
            for _ in range(2)
        ]
        assert all(r.status_code == 200 for r in responses)
        assert all(r.json()["stage_status"]["asr_hints"] == status for r in responses)
        assert responses[1].json()["stage_status"]["context"] == "hit"
        assert bool(responses[0].json()["warnings"]) is (status == "unsupported")
        assert len(collections) == 1
        assert all(ctx.summary == "project only" for ctx in fusion_inputs)
        if status == "enabled":
            assert all(ctx.summary == "project only" for ctx in asr_inputs)
        else:
            assert asr_inputs == [None, None]


def test_cli_default_and_flags_match_pipeline_policy(app_under_review):
    module = app_under_review.pipeline
    # Read the same checkout as the app fixture, without replacing shared code.
    path = Path(module.__file__).parents[1] / "cli.py"
    spec = importlib.util.spec_from_file_location("review_cli_readonly", path)
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    parser = cli.build_parser()
    for command in ("transcribe", "serve", "desktop"):
        args = [command] + (["fixture.wav"] if command == "transcribe" else [])
        default = parser.parse_args(args)
        assert default.asr_hints == module.PipelineOptions().asr_hints is False
        assert default.fusion_mode == module.PipelineOptions().fusion_mode == "conservative"
        assert parser.parse_args(args + ["--asr-hints"]).asr_hints is True
        assert parser.parse_args(args + ["--asr-hints", "--no-asr-hints"]).asr_hints is False
    desktop = parser.parse_args(["desktop"])
    assert desktop.output == "plain" and desktop.include_system_note is False
    explicit = parser.parse_args(["desktop", "--output", "annotated", "--include-system-note"])
    assert explicit.output == "annotated" and explicit.include_system_note is True


@pytest.mark.parametrize("stage", ["decoder", "resolver"])
def test_cloud_refuses_before_import_or_inference_unless_explicitly_enabled(
    app_under_review, monkeypatch, audio, stage
):
    module = app_under_review.pipeline
    imported = []
    monkeypatch.setattr(
        module,
        "_symbol",
        lambda targets: (
            imported.append(targets) or pytest.fail("must refuse cloud before component import")
        ),
    )
    with pytest.raises(module.CloudNotAllowed):
        module.create_pipeline(
            module.PipelineOptions(model="cloud/model", **{stage: "review_plugin:call"})
        )
    assert imported == []

    class Engine:
        def transcribe(self, audio, ctx):
            return Transcript("local transcript")

    with pytest.raises(module.CloudNotAllowed):
        module.Pipeline(
            Engine(),
            options=module.PipelineOptions(model="cloud/model"),
            **{stage: lambda **kwargs: None},
        )

    def unsafe_default(rich, ctx):
        pytest.fail("callable without explicit model must not dispatch")

    p = module.create_pipeline(
        module.PipelineOptions(device="cpu", fusion="none", **{stage: "review_plugin:call"})
    )
    p.asr = Engine()
    p.use_gpu_lock = False
    monkeypatch.setattr(
        module, "_symbol", lambda targets: imported.append(targets) or unsafe_default
    )
    with pytest.raises(module.PipelineError, match="explicit model"):
        p.transcribe(audio)
    assert len(imported) == 1

    calls = []

    def permitted(**kwargs):
        calls.append(kwargs["model"])
        return kwargs["rich"] if stage == "decoder" else "resolved"

    p = module.Pipeline(
        Engine(),
        options=module.PipelineOptions(model="cloud/model", allow_cloud=True),
        use_gpu_lock=False,
        **{stage: permitted},
    )
    p.transcribe(audio)
    assert calls == ["cloud/model"]


@pytest.mark.parametrize(
    "selection",
    ["direct", "contextvoice.decoder:decode", "contextvoice.decoder.api:decode", "decode"],
)
def test_public_and_class_decoder_preserve_rich_identity_spans_and_phone_evidence(
    app_under_review, monkeypatch, audio, selection
):
    module = app_under_review.pipeline
    from contextvoice import decoder
    from contextvoice.decoder import api

    base = Transcript("Use state,  please!", nbest=[("useState please", -0.2)])
    phones = PhoneSeq([Phone("u", 0.1, 0.2, 0.8)], engine="fake")
    term = Term("useState", ["use state"])
    rich = RichTranscript(
        [
            Span(
                "Use state,  please!",
                0.1,
                0.8,
                [Candidate(base.text, 0.7), Candidate(term.text, 0.6, "context", term)],
            )
        ],
        base,
        phones,
    )
    context = ContextBundle([term])
    seen = []

    class FakeDecoder:
        def __init__(self, model, chat_fn=None):
            assert model == "ollama/qwen2.5:3b"

        def decode(self, incoming, ctx):
            seen.append((incoming, ctx))
            assert incoming.spans is rich.spans
            assert incoming.base is base and incoming.phones is phones
            return SimpleNamespace(rich=incoming, status="abstained")

        def transcribe(self, *args):
            pytest.fail("fused rich spans must not be rebuilt from base ASR")

    monkeypatch.setattr(api, "ConstrainedSpanDecoder", FakeDecoder)
    monkeypatch.setattr(decoder, "ConstrainedSpanDecoder", FakeDecoder)
    p = module.create_pipeline(
        module.PipelineOptions(
            device="cpu", fusion="none", decoder=selection if selection != "direct" else "none"
        )
    )
    p.asr = SimpleNamespace(transcribe=lambda *args: base)
    p.fusion = lambda *args: rich
    p.use_gpu_lock = False
    if selection == "direct":
        p.decoder = api.decode
    result = p.transcribe(audio, ctx=context)
    assert len(seen) == 1 and seen[0][1] is context
    assert result.rich.spans is rich.spans
    assert result.rich.base is base and result.rich.phones is phones
    assert result.text == base.text
    assert "useState" in result.format("annotated")
    assert result.rich.spans[0].start == 0.1 and result.rich.spans[0].end == 0.8


def test_plain_fallback_and_reference_blind_evaluator_keep_exact_text(app_under_review, audio):
    module = app_under_review.pipeline
    text = "Keep  spaces, punctuation!\nSecond line."
    context = ContextBundle([Term("projectIdentifier")], summary="permitted context")
    seen = []

    class Engine:
        def transcribe(self, audio, ctx):
            seen.append(ctx)
            return Transcript(text)

    p = module.Pipeline(
        Engine(), options=module.PipelineOptions(asr_hints=True), use_gpu_lock=False
    )
    adapter = p.as_evaluator()
    assert list(inspect.signature(adapter).parameters) == ["audio", "context"]
    result = adapter(audio, context)
    assert result.transcript == text
    assert seen == [context]
    assert all(math.isfinite(v) and v >= 0 for v in result.stage_latencies_ms.values())
    with pytest.raises(TypeError):
        adapter(audio, context, reference="forbidden", target_terms=["forbidden"])


def test_real_evaluator_changing_reference_and_targets_never_changes_app_input(
    app_under_review, tmp_path, wav_bytes
):
    from contextvoice.eval import evaluate

    module = app_under_review.pipeline
    (tmp_path / "audio.wav").write_bytes(wav_bytes)
    contexts = tmp_path / "contexts"
    contexts.mkdir()
    (contexts / "project.json").write_text(
        json.dumps(
            {
                "summary": "permitted context",
                "terms": [{"text": "useState"}, {"text": "ClickHouse"}],
            }
        ),
        encoding="utf-8",
    )
    seen = []

    class Engine:
        def transcribe(self, audio, ctx):
            seen.append((audio.copy(), ctx))
            return Transcript("useState")

    p = module.Pipeline(
        Engine(), options=module.PipelineOptions(asr_hints=True), use_gpu_lock=False
    )
    rows = []
    for reference, target in (("useState", "useState"), ("ClickHouse", "ClickHouse")):
        manifest = tmp_path / "manifest.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "id": "same",
                    "audio": "audio.wav",
                    "text": reference,
                    "target_terms": [target],
                    "context_id": "project",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        report = evaluate(
            manifest,
            p.as_evaluator(),
            provenance={"execution_mode": "scripted", "benchmark_eligibility": "fixture"},
        )
        assert report["summary"]["failed"] == 0
        assert report["measurement"]["reference_exposure"] == "withheld"
        rows.append(report["utterances"][0])
    assert [row["hypothesis"] for row in rows] == ["useState", "useState"]
    assert [row["metrics"]["target_hits"] for row in rows] == [1, 0]
    assert len(seen) == 2 and (seen[0][0] == seen[1][0]).all()
    assert seen[0][1] == seen[1][1]
    assert seen[0][1].summary == "permitted context"


@pytest.mark.parametrize(
    "heard,identifier", [("use state", "useState"), ("click house", "ClickHouse")]
)
def test_advertised_default_conservative_policy_retains_common_language(
    app_under_review, audio, heard, identifier
):
    module = app_under_review.pipeline
    p = module.create_pipeline(module.PipelineOptions(device="cpu"))
    p.asr = SimpleNamespace(transcribe=lambda *args: Transcript(heard))
    context = ContextBundle([Term(identifier, [heard], kind="identifier")])
    result = p.transcribe(audio, ctx=context)
    assert p.options.fusion_mode == "conservative"
    assert result.text == heard, (
        "advertised conservative configuration silently used legacy replacement"
    )
    assert identifier in result.format("annotated")


@pytest.mark.parametrize(
    "output,note", [("plain", False), ("annotated", False), ("annotated", True)]
)
def test_annotated_delivery_and_note_are_explicit_and_preserve_rich_candidates(
    app_under_review, audio, output, note
):
    module = app_under_review.desktop
    from contextvoice.resolve import RICH_SYSTEM_NOTE

    rich = RichTranscript(
        [Span("use state", 0, 1, [Candidate("use state", 0.8), Candidate("useState", 0.7)])],
        Transcript("use state"),
    )
    result = app_under_review.pipeline.PipelineResult(
        rich, ContextBundle(), resolved="resolved text"
    )
    captured, copied, pasted = [], [], []
    target = module.FocusTarget(1, 2)
    rec = SimpleNamespace(start=lambda: None, stop=lambda: (audio, 16000), close=lambda: None)
    ptt = module.PushToTalk(
        rec,
        lambda *args: result,
        output=output,
        include_system_note=note,
        foreground=lambda: target,
        on_result=captured.append,
        on_status=lambda _: None,
        paster=module.ClipboardPaster(
            foreground=lambda: target, copy=copied.append, paste_keys=lambda: pasted.append(True)
        ),
    )
    try:
        assert ptt.press() and ptt.release()
        ptt.wait(3)
    finally:
        ptt.close()
    expected = result.format(output)
    if note:
        expected = RICH_SYSTEM_NOTE.rstrip() + "\n\n" + expected
    assert captured == copied == [expected]
    assert pasted == [True]
    assert rich.spans[0].candidates[0].text == "use state"
    with pytest.raises(app_under_review.pipeline.PipelineError):
        module.PushToTalk(None, None, output="plain", include_system_note=True)


def test_remote_annotated_json_preserves_alternatives_and_remote_optin(
    app_under_review, monkeypatch, audio
):
    module = app_under_review.desktop
    annotated = '[[heard "use state" | use state 0.80 | useState 0.70]]'
    calls = []

    def post(url, **kwargs):
        calls.append(kwargs)
        return httpx.Response(200, json={"text": "use state", "annotated": annotated})

    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(app_under_review.pipeline.PipelineError, match="allow-remote"):
        module.RemoteTranscriber("https://remote.invalid", output="annotated")
    assert calls == []
    remote = module.RemoteTranscriber("http://127.0.0.1:8765", output="annotated")
    assert remote(audio, 16000) == annotated
    assert calls[0]["follow_redirects"] is False
    assert calls[0]["params"] == [("output", "annotated")]
