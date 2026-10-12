"""Offline acceptance of cleanup failures and fail-closed app configuration."""

import asyncio
import inspect
import socket
import sys
import threading
import traceback
from contextlib import contextmanager

import pytest

from contextvoice.app import desktop, server
from contextvoice.app import pipeline as pipeline_module
from contextvoice.app.pipeline import (
    ConfigurationError,
    PipelineError,
    PipelineOptions,
    create_pipeline,
)
from contextvoice.app.worker import PipelineWorker
from contextvoice.cli import app as cli
from contextvoice.types import PhoneSeq, Transcript


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    from contextvoice import llm
    from contextvoice.app import clipboard

    def denied(*args, **kwargs):
        pytest.fail("Unmocked hardware, model, clipboard or network access")

    original_connect = socket.socket.connect

    def connect(sock, address):
        caller = sys._getframe(1)
        if (
            caller.f_code.co_filename == socket.__file__
            and caller.f_code.co_name == "_fallback_socketpair"
        ):
            return original_connect(sock, address)
        denied()

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", denied)
    monkeypatch.setattr(llm, "chat", denied)
    monkeypatch.setattr(pipeline_module, "_symbol", denied)
    monkeypatch.setattr(clipboard, "_WindowsAPI", denied)


@pytest.mark.parametrize("fail_asr,fail_phonetic", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("fail_session", [False, True])
def test_owned_cleanup_preserves_first_failure_and_owner_lifetime(
    monkeypatch, audio, fail_asr, fail_phonetic, fail_session
):
    from contextvoice import util

    events = []
    guarded = False
    session_error = RuntimeError("session failed")
    asr_error = RuntimeError("asr failed")
    phonetic_error = RuntimeError("phonetic failed")

    @contextmanager
    def guard():
        nonlocal guarded
        assert not guarded
        guarded = True
        try:
            yield
        finally:
            guarded = False

    def record(name):
        events.append((name, threading.get_ident()))

    class ASR:
        def __init__(self, device):
            record("asr-load")

        @contextmanager
        def session(self):
            record("enter")
            try:
                yield self
            finally:
                record("exit")
                if fail_session:
                    raise session_error

        def transcribe(self, audio, ctx=None):
            record("infer")
            return Transcript("offline")

        def close(self):
            assert guarded
            record("asr-close")
            if fail_asr:
                raise asr_error

    class Phonetic:
        def __init__(self, device):
            record("phonetic-load")

        def recognize(self, audio):
            return PhoneSeq()

        def close(self):
            assert guarded
            record("phonetic-close")
            if fail_phonetic:
                raise phonetic_error

    monkeypatch.setattr(util, "gpu_lock", guard)
    monkeypatch.setattr(
        pipeline_module, "_symbol", lambda targets: ASR if targets == ["fake:ASR"] else Phonetic
    )
    pipeline = create_pipeline(
        PipelineOptions(
            asr="fake:ASR",
            phonetic="fake:Phonetic",
            fusion="none",
            device="cpu",
            keep_model_loaded=True,
        )
    )
    pipeline.use_gpu_lock = True  # Exercise the lifetime guard using only our fake lock.
    worker = PipelineWorker(pipeline)
    expected = session_error if fail_session else asr_error if fail_asr else phonetic_error
    worker.call("transcribe", audio)
    with pytest.raises(RuntimeError) as caught:
        worker.close()
    assert caught.value is expected
    names = [name for name, _ in events]
    assert names[-3:] == ["exit", "asr-close", "phonetic-close"]
    assert pipeline.asr.instance is pipeline.phonetic.instance is None
    assert len({owner for _, owner in events}) == 1
    assert events[0][1] != threading.get_ident()
    assert not guarded
    assert worker.residency["state"] == "closed"
    assert not worker.residency["session_active"]
    assert not any(thread.is_alive() for thread in worker._executor._threads)
    with pytest.raises(PipelineError, match="closed"):
        worker.call("prepare_context")
    pipeline.close()  # Detached engines are never closed or loaded a second time.
    assert [name for name, _ in events] == names


@pytest.mark.parametrize("seconds", [float("nan"), float("inf"), -float("inf"), 0.0, -1.0])
@pytest.mark.parametrize("entry", ["server", "recorder", "controller", "desktop"])
def test_invalid_duration_rejected_before_any_resource_is_created(monkeypatch, seconds, entry):
    def denied(*args, **kwargs):
        pytest.fail("Invalid configuration allocated a resource")

    monkeypatch.setattr(server, "create_pipeline", denied)
    monkeypatch.setattr(server, "PipelineWorker", denied)
    monkeypatch.setattr(desktop, "create_pipeline", denied)
    with pytest.raises(ConfigurationError, match="finite and positive"):
        if entry == "server":
            server.create_app(max_duration_seconds=seconds)
        elif entry == "recorder":
            desktop.MicrophoneRecorder(max_seconds=seconds)
        elif entry == "controller":
            desktop.PushToTalk(object(), denied, max_seconds=seconds)
        else:
            desktop.run_desktop(max_seconds=seconds)


@pytest.mark.parametrize("command", ["serve", "desktop"])
@pytest.mark.parametrize("seconds", ["nan", "inf", "-inf"])
def test_cli_invalid_duration_is_actionable_configuration_error(command, seconds, capsys):
    assert cli([command, f"--max-seconds={seconds}"]) == 2
    assert "finite and positive" in capsys.readouterr().err


@pytest.mark.parametrize("age", [float("nan"), float("inf"), -float("inf"), -1.0])
def test_options_reject_nonfinite_context_deadlines_before_construction(age):
    with pytest.raises(ConfigurationError, match="finite and nonnegative"):
        create_pipeline(PipelineOptions(context_max_age=age))


@pytest.mark.parametrize("limit", [float("nan"), float("inf"), 1.5, True, 0, -1])
def test_server_byte_limit_is_positive_integer(limit):
    with pytest.raises(ConfigurationError, match="positive integer"):
        server.create_app(max_audio_bytes=limit)


@pytest.mark.parametrize(
    "token", ["", "PRIVATE-\xff", "PRIVATE-\u2603", "PRIVATE-\n", "PRIVATE- secret"]
)
def test_configured_bearer_rejected_without_echoing_secret(token, caplog):
    with pytest.raises(ConfigurationError) as caught:
        server.create_app(token=token)
    assert "PRIVATE" not in str(caught.value)
    assert "PRIVATE" not in caplog.text


@pytest.mark.parametrize(
    "authorization",
    [
        [b"Bearer PRIVATE-\xff"],
        [b"Bearer PRIVATE-\x00"],
        [b"Bearer PRIVATE-secret", b"Bearer PRIVATE-secret"],
    ],
)
def test_malformed_bearer_keeps_normal_401_headers_without_reading_body(
    pipeline, authorization, caplog
):
    app = server.create_app(pipeline, token="PRIVATE-secret")
    messages = []

    async def receive():
        pytest.fail("Unauthorized request consumed its body")

    async def send(message):
        messages.append(message)

    async def scenario():
        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/console/",
                "raw_path": b"/console/",
                "query_string": b"",
                "server": ("127.0.0.1", 8765),
                "client": ("127.0.0.1", 1234),
                "headers": [(b"host", b"127.0.0.1:8765")]
                + [(b"authorization", value) for value in authorization],
            },
            receive,
            send,
        )

    try:
        asyncio.run(scenario())
        response = messages[0]
        assert response["status"] == 401
        headers = dict(response["headers"])
        assert headers[b"x-frame-options"] == b"DENY"
        assert headers[b"x-content-type-options"] == b"nosniff"
        assert b"frame-ancestors 'none'" in headers[b"content-security-policy"]
        assert b"PRIVATE" not in b"".join(message.get("body", b"") for message in messages)
        assert "PRIVATE" not in caplog.text
    finally:
        app.state.worker.close()


def test_normal_acall_propagates_native_baseexception_without_request_cancellation(pipeline):
    class NativeInterrupt(BaseException):
        pass

    original = NativeInterrupt("native call interrupted")

    def interrupted():
        raise original

    pipeline.prepare_context = interrupted
    worker = PipelineWorker(pipeline)

    async def scenario():
        with pytest.raises(NativeInterrupt) as caught:
            await worker.acall("prepare_context")
        assert caught.value is original

    try:
        asyncio.run(scenario())
    finally:
        worker.close()
    assert not any(thread.is_alive() for thread in worker._executor._threads)


def test_invalid_component_diagnostic_never_formats_defaults_annotations_or_values():
    class PrivateValue:
        def __repr__(self):
            pytest.fail("Error construction formatted a private value")

    private = PrivateValue()

    def extension(required_argument, credential: private = private):
        pytest.fail("Invalid extension executed")

    with pytest.raises(PipelineError, match="Missing required parameters: required_argument"):
        pipeline_module._invoke(extension, {"credential": private})


@pytest.mark.parametrize("operation", ["inspect", "bind"])
def test_custom_signature_errors_are_redacted_even_in_formatted_tracebacks(monkeypatch, operation):
    sentinel = "Private" + "WrapperBindingCredential"

    def extension(optional=None):
        pytest.fail("Invalid extension executed")

    class Signature(inspect.Signature):
        def bind(self, *args, **kwargs):
            raise TypeError(sentinel)

    if operation == "bind":
        extension.__signature__ = Signature.from_callable(extension)
    else:

        def fail_inspection(function):
            raise ValueError(sentinel)

        monkeypatch.setattr(pipeline_module.inspect, "signature", fail_inspection)
    with pytest.raises(PipelineError) as caught:
        pipeline_module._invoke(extension, {})
    assert sentinel not in str(caught.value)
    assert sentinel not in "".join(traceback.format_exception(caught.value))
