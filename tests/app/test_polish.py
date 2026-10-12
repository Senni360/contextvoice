"""Product defaults and delivery contracts, without microphones, models or network."""

import sys
import warnings
from dataclasses import asdict
from types import ModuleType, SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from contextvoice.app import Pipeline, PipelineOptions, create_pipeline
from contextvoice.app.desktop import PushToTalk, RemoteTranscriber
from contextvoice.app.pipeline import CloudNotAllowed, PipelineError, PipelineResult
from contextvoice.app.server import create_app
from contextvoice.cli import app, build_parser
from contextvoice.types import Candidate, RichTranscript, Span, Transcript


@pytest.mark.parametrize("hints", [False, True])
def test_collected_context_reaches_fusion_independently_of_asr_hints(asr, audio, context, hints):
    seen = []

    def fusion(transcript, phones, ctx):
        seen.append(ctx)
        return RichTranscript(
            [Span(transcript.text, 0, 1, [Candidate(transcript.text, 1)])], transcript
        )

    p = Pipeline(
        asr,
        collector=lambda **kwargs: context,
        fusion=fusion,
        options=PipelineOptions(asr_hints=hints),
        use_gpu_lock=False,
    )
    p.prepare_context(repo="repo")
    first = p.transcribe(audio, repo="repo")
    second = p.transcribe(audio, repo="repo")
    assert all(ctx == context for ctx in seen)
    assert all(ctx == (context if hints else None) for _, ctx in asr.calls)
    assert first.context == second.context == context
    assert second.stage_status["context"] == "hit"
    assert second.stage_status["asr_hints"] == ("enabled" if hints else "disabled")


@pytest.mark.parametrize("hints", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_real_parakeet_never_receives_unsupported_hints(monkeypatch, audio, context, hints, lazy):
    from contextvoice.asr import ParakeetEngine

    backend = SimpleNamespace(recognize=lambda *args, **kwargs: "use state")
    engine = ParakeetEngine(device="cpu", backend_factory=lambda *args, **kwargs: backend)
    backend.with_timestamps = lambda: backend
    options = PipelineOptions(asr="parakeet", device="cpu", fusion="none", asr_hints=hints)
    if lazy:
        import contextvoice.asr

        monkeypatch.setattr(contextvoice.asr, "ParakeetEngine", lambda device: engine)
        p = create_pipeline(options)
    else:
        p = Pipeline(engine, options=options, use_gpu_lock=False)
    try:
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            result = p.transcribe(audio, ctx=context)
        assert not captured
        assert engine._warned_context is False
        assert result.context is context
        assert result.stage_status["asr_hints"] == ("unsupported" if hints else "disabled")
        assert bool(result.warnings) is hints
    finally:
        p.close()
        engine.close()


@pytest.mark.parametrize("hints", [False, True])
def test_hints_do_not_grant_cloud_permission(hints):
    with pytest.raises(CloudNotAllowed):
        create_pipeline(PipelineOptions(asr_hints=hints, resolver="llm", model="cloud/model"))
    configured = create_pipeline(
        PipelineOptions(asr_hints=hints, resolver="llm", model="cloud/model", allow_cloud=True)
    )
    assert configured.options.allow_cloud
    assert configured.asr.instance is None
    configured.use_gpu_lock = False
    configured.close()


def test_structured_options_health_and_server_owned_hints(asr, context, wav_bytes):
    options = PipelineOptions(**asdict(PipelineOptions(asr_hints=True, device="cpu")))
    p = Pipeline(asr, options=options, collector=lambda **kwargs: context, use_gpu_lock=False)
    with TestClient(create_app(p)) as client:
        health = client.get("/health").json()
        assert health["engines"]["asr_hints"] is True
        assert health["engines"]["fusion_mode"] == "conservative"
        assert health["local_only"] is True
        result = client.post(
            "/transcribe?asr_hints=false&repo=repo",
            content=wav_bytes,
            headers={"Content-Type": "audio/wav"},
        )
        assert result.status_code == 200
        assert result.json()["stage_status"]["asr_hints"] == "enabled"
        assert asr.calls[0][1] is context
    with pytest.raises(PipelineError, match="boolean"):
        PipelineOptions(asr_hints="false").validate()


@pytest.mark.parametrize("command", ["transcribe", "serve", "desktop"])
def test_cli_hint_defaults_and_explicit_flags(command):
    prefix = [command] + (["file.wav"] if command == "transcribe" else [])
    parser = build_parser()
    assert parser.parse_args(prefix).asr_hints is False
    assert parser.parse_args(prefix + ["--asr-hints"]).asr_hints is True
    assert parser.parse_args(prefix + ["--asr-hints", "--no-asr-hints"]).asr_hints is False
    assert parser.parse_args(prefix).fusion_mode == "conservative"


def test_desktop_cli_passes_output_note_and_options_without_os_access(monkeypatch):
    import contextvoice.app.desktop

    seen = []
    monkeypatch.setattr(
        contextvoice.app.desktop, "run_desktop", lambda **kwargs: seen.append(kwargs)
    )
    assert (
        app(
            [
                "desktop",
                "--output",
                "annotated",
                "--include-system-note",
                "--asr-hints",
                "--fusion-mode",
                "identifier_dictation",
            ]
        )
        == 0
    )
    assert seen[0]["output"] == "annotated"
    assert seen[0]["include_system_note"] is True
    assert seen[0]["paste"] is False
    assert seen[0]["options"].asr_hints is True
    assert seen[0]["options"].fusion_mode == "identifier_dictation"


def _rich_result(context):
    heard = "Use state,  then click house!"
    rich = RichTranscript(
        [Span(heard, 0, 1, [Candidate(heard, 0.9), Candidate("useState", 0.8)])], Transcript(heard)
    )
    return PipelineResult(rich, context, resolved="resolved text")


@pytest.mark.parametrize(
    "output,note", [("plain", False), ("annotated", False), ("annotated", True)]
)
def test_desktop_formatting_preserves_rich_order_and_whitespace(audio, context, output, note):
    from contextvoice.resolve import RICH_SYSTEM_NOTE

    class Recorder:
        def start(self):
            pass

        def stop(self):
            return audio, 16000

    result = _rich_result(context)
    captured = []
    controller = PushToTalk(
        Recorder(),
        lambda *args: result,
        output=output,
        include_system_note=note,
        on_result=captured.append,
        foreground=lambda: pytest.fail("no focus access"),
        on_status=lambda _: None,
    )
    try:
        controller.press()
        controller.release()
        controller.wait(5)
    finally:
        controller.close()
    expected = result.format(output)
    if note:
        expected = RICH_SYSTEM_NOTE.rstrip() + "\n\n" + expected
        assert "Your only task is to reconstruct" not in captured[0]
    assert captured == [expected]
    assert result.rich.spans[0].candidates[0].text == result.rich.base.text


@pytest.mark.parametrize("output", ["plain", "annotated"])
@pytest.mark.parametrize("json_protocol", [False, True])
def test_remote_transcriber_selects_format_without_changing_protocol(
    monkeypatch, audio, context, output, json_protocol
):
    result = _rich_result(context)

    def post(url, **kwargs):
        assert ("output", output) in kwargs["params"]
        assert kwargs["follow_redirects"] is False
        return (
            httpx.Response(200, json=result.to_dict())
            if json_protocol
            else httpx.Response(200, text=result.format(output))
        )

    monkeypatch.setattr(httpx, "post", post)
    assert RemoteTranscriber("http://localhost:8765", output=output)(audio, 16000) == result.format(
        output
    )


def test_bad_remote_json_does_not_deliver_serialized_payload(monkeypatch, audio):
    monkeypatch.setattr(
        httpx, "post", lambda *args, **kwargs: httpx.Response(200, json={"text": "plain"})
    )
    with pytest.raises(PipelineError, match="annotated output field"):
        RemoteTranscriber("http://localhost:8765", output="annotated")(audio, 16000)


def test_system_note_requires_annotated_before_recording():
    with pytest.raises(PipelineError, match="requires --output annotated"):
        PushToTalk(None, None, include_system_note=True)


def test_silent_output_does_not_become_a_note_only_paste(audio):
    from contextvoice.app.desktop import ClipboardPaster, FocusTarget

    recorder = SimpleNamespace(start=lambda: None, stop=lambda: (audio, 16000))
    captured = []
    copied = []
    target = FocusTarget(1, 2)
    controller = PushToTalk(
        recorder,
        lambda *args: "",
        output="annotated",
        include_system_note=True,
        foreground=lambda: target,
        paster=ClipboardPaster(foreground=lambda: target, copy=copied.append),
        on_result=captured.append,
        on_status=lambda _: None,
    )
    try:
        controller.press()
        controller.release()
        controller.wait(5)
    finally:
        controller.close()
    assert captured == [""]
    assert not copied


def test_doctor_lazily_forwards_its_own_flags(monkeypatch):
    doctor = ModuleType("contextvoice.doctor")
    seen = []
    doctor.main = lambda argv: seen.append(argv) or 0
    monkeypatch.setitem(sys.modules, "contextvoice.doctor", doctor)
    assert app(["doctor", "--json", "--metadata-only"]) == 0
    assert seen == [["--json", "--metadata-only"]]


def test_doctor_missing_is_actionable(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "contextvoice.doctor", None)
    assert app(["doctor"]) == 2
    assert "not merged yet" in capsys.readouterr().err


@pytest.mark.parametrize("mode", ["conservative", "identifier_dictation"])
@pytest.mark.parametrize("fusion", ["auto", "phonetic"])
def test_builtin_fusion_receives_selected_mode(monkeypatch, audio, context, asr, mode, fusion):
    import contextvoice.fusion

    seen = []

    def fuse(transcript, phones, ctx, *, config):
        seen.append((ctx, config.mode))
        return _rich_result(ctx).rich

    monkeypatch.setattr(
        contextvoice.fusion, "FusionConfig", lambda mode: SimpleNamespace(mode=mode)
    )
    monkeypatch.setattr(contextvoice.fusion, "fuse", fuse)
    plugin = ModuleType("polish_asr")
    plugin.Engine = lambda: asr
    monkeypatch.setitem(sys.modules, "polish_asr", plugin)
    p = create_pipeline(
        PipelineOptions(asr="polish_asr:Engine", device="cpu", fusion=fusion, fusion_mode=mode)
    )
    try:
        p.transcribe(audio, ctx=context)
        assert seen == [(context, mode)]
        assert asr.calls[0][1] is None
    finally:
        p.close()


@pytest.mark.parametrize(
    "heard,identifier", [("use state", "useState"), ("click house", "ClickHouse")]
)
@pytest.mark.parametrize("mode", ["conservative", "identifier_dictation"])
def test_actual_fusion_policy_keeps_heard_first_unless_selected(
    monkeypatch, audio, heard, identifier, mode
):
    import inspect

    from contextvoice.fusion import FusionConfig
    from contextvoice.types import ContextBundle, Term

    if "mode" not in inspect.signature(FusionConfig).parameters:
        pytest.skip("The fusion owner's mode policy has not reached main yet")
    context = ContextBundle(terms=[Term(identifier, [heard], kind="identifier")])
    plugin = ModuleType("polish_policy_asr")
    plugin.Engine = lambda: SimpleNamespace(transcribe=lambda audio, ctx: Transcript(heard))
    monkeypatch.setitem(sys.modules, "polish_policy_asr", plugin)
    p = create_pipeline(
        PipelineOptions(asr="polish_policy_asr:Engine", device="cpu", fusion_mode=mode)
    )
    try:
        result = p.transcribe(audio, ctx=context)
        assert result.text == (heard if mode == "conservative" else identifier)
        assert identifier in result.format("annotated")
        if mode == "conservative":
            assert result.rich.spans[0].candidates[0].text == heard
            assert result.rich.spans[0].ambiguous
    finally:
        p.close()
