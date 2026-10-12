"""Independent interactions beyond the implementation's isolated error cases."""

import asyncio
import io
import threading
from contextlib import contextmanager

import httpx
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from contextvoice.app import pipeline as pipeline_module
from contextvoice.app.pipeline import Pipeline, PipelineError, PipelineOptions, create_pipeline
from contextvoice.app.server import create_app
from contextvoice.app.worker import PipelineWorker
from contextvoice.cli import app as cli
from contextvoice.types import PhoneSeq, Transcript


def wav(frames=320, rate=16000):
    body = io.BytesIO()
    sf.write(body, np.zeros(frames, dtype=np.float32), rate, format="WAV")
    return body.getvalue()


class NativeCleanupInterrupt(BaseException):
    """Model an interrupted close without stopping pytest's event loop."""


@pytest.mark.parametrize(
    "first_error",
    [
        RuntimeError,
        OSError,
        pytest.param(
            NativeCleanupInterrupt,
            marks=pytest.mark.xfail(
                strict=True,
                reason="R2-F1: native cleanup BaseException replaces request cancellation",
            ),
        ),
    ],
)
def test_cancel_shutdown_drains_before_both_failing_native_closes(monkeypatch, first_error):
    events = []
    entered, release, close_entered, close_release, shutdown_queued = (
        threading.Event() for _ in range(5)
    )
    original_error = first_error("first owned close")
    calls = 0

    def record(name):
        events.append((name, threading.get_ident()))

    class ASR:
        def __init__(self, device):
            record("load-asr")

        @contextmanager
        def session(self):
            record("session-enter")
            try:
                yield self
            finally:
                record("session-exit")

        def transcribe(self, audio, ctx=None):
            nonlocal calls
            calls += 1
            record("infer")
            if calls == 2:
                entered.set()
                assert release.wait(3)
            return Transcript("safe")

        def close(self):
            record("close-asr")
            close_entered.set()
            assert close_release.wait(3)
            raise original_error

    class Phones:
        def __init__(self, device):
            record("load-phones")

        def recognize(self, audio):
            record("phones")
            return PhoneSeq()

        def close(self):
            record("close-phones")
            raise RuntimeError("second owned close")

    monkeypatch.setattr(
        pipeline_module, "_symbol", lambda targets: ASR if targets == ["review:ASR"] else Phones
    )
    pipeline = create_pipeline(
        PipelineOptions(
            asr="review:ASR",
            phonetic="review:Phones",
            fusion="none",
            device="cpu",
            keep_model_loaded=True,
        )
    )
    worker = PipelineWorker(pipeline)
    audio = np.zeros(320, dtype=np.float32)
    worker.call("transcribe", audio)  # Both engines loaded; session remains warm.
    submit = worker._executor.submit

    def observe(function, *args, **kwargs):
        result = submit(function, *args, **kwargs)
        if function == worker._finish:
            shutdown_queued.set()
        return result

    monkeypatch.setattr(worker._executor, "submit", observe)

    def close_result():
        try:
            worker.close()
        except BaseException as error:  # noqa: BLE001 - transport interrupt identity as data
            return error
        pytest.fail("Owned cleanup failure was swallowed")

    async def scenario():
        gate = asyncio.Lock()

        async def request():
            async with gate:
                return await worker.acall("transcribe", audio)

        task = asyncio.create_task(request())
        closer = None
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            task.cancel()
            await asyncio.sleep(0)
            closer = asyncio.create_task(asyncio.to_thread(close_result))
            assert await asyncio.to_thread(shutdown_queued.wait, 2)
            with pytest.raises(PipelineError, match="closed"):
                worker.submit("prepare_context")
            assert gate.locked() and not task.done()
            assert not any(name.startswith("close-") for name, _ in events)
            release.set()
            assert await asyncio.to_thread(close_entered.wait, 2)
            for _ in range(5):
                task.cancel()
                await asyncio.sleep(0)
                assert gate.locked() and not task.done() and not closer.done()
            assert worker.residency["session_active"] is False
            close_release.set()
            try:
                await asyncio.wait_for(task, 2)
            except BaseException as error:  # noqa: BLE001 - inspect cancellation precedence
                request_error = error
            else:
                pytest.fail("Cancelled request returned a transcript")
            assert await asyncio.wait_for(closer, 2) is original_error
            assert not gate.locked()
            return request_error
        finally:
            release.set()
            close_release.set()
            await asyncio.gather(task, return_exceptions=True)
            if closer is not None:
                await closer
            await asyncio.to_thread(close_result)

    request_error = asyncio.run(scenario())
    names = [name for name, _ in events]
    assert names[-3:] == ["session-exit", "close-asr", "close-phones"]
    assert names.count("session-enter") == names.count("session-exit") == 1
    assert len({owner for _, owner in events}) == 1
    assert events[0][1] != threading.get_ident()
    assert pipeline.asr.instance is pipeline.phonetic.instance is None
    assert worker.residency["state"] == "closed"
    assert not any(thread.is_alive() for thread in worker._executor._threads)
    assert isinstance(request_error, asyncio.CancelledError)


@pytest.mark.parametrize("path", ["/console", "/console/", "/console/missing.js"])
@pytest.mark.parametrize(
    "credentials",
    [
        [b"Bearer \xe2\x98\x83"],
        [b"Bearer \x80\xff"],
        [b"Bearer r2!token", b"Bearer \xff"],
        [b"Bearer \xff", b"Bearer r2!token"],
    ],
)
def test_malformed_auth_with_matching_origin_then_valid_audio_recovers(path, credentials, caplog):
    calls = []

    class ASR:
        def transcribe(self, audio, ctx=None):
            calls.append(len(audio))
            return Transcript("recovered")

    pipeline = Pipeline(ASR(), options=PipelineOptions(device="cpu", fusion="none"))
    application = create_app(pipeline, token="r2!token")

    async def scenario():
        messages = []

        async def receive():
            pytest.fail("Malformed authentication consumed audio")

        async def send(message):
            messages.append(message)

        async with application.router.lifespan_context(application):
            await application(
                {
                    "type": "http",
                    "asgi": {"version": "3.0"},
                    "http_version": "1.1",
                    "method": "POST",
                    "scheme": "http",
                    "path": path,
                    "raw_path": path.encode(),
                    "query_string": b"",
                    "server": ("127.0.0.1", 8765),
                    "client": ("127.0.0.1", 1234),
                    "headers": [
                        (b"host", b"127.0.0.1:8765"),
                        (b"origin", b"http://127.0.0.1:8765"),
                        (b"content-type", b"audio/wav"),
                    ]
                    + [(b"authorization", value) for value in credentials],
                },
                receive,
                send,
            )
            assert messages[0]["status"] == 401
            headers = dict(messages[0]["headers"])
            assert headers[b"x-frame-options"] == b"DENY"
            assert headers[b"x-content-type-options"] == b"nosniff"
            assert headers[b"content-security-policy"] == (
                b"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; "
                b"object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
            )
            assert b"r2!token" not in b"".join(message.get("body", b"") for message in messages)
            assert calls == []
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=application), base_url="http://127.0.0.1:8765"
            ) as client:
                response = await client.post(
                    "/transcribe",
                    content=wav(),
                    headers={
                        "Authorization": "Bearer r2!token",
                        "Origin": "http://127.0.0.1:8765",
                        "Content-Type": "audio/wav",
                    },
                )
                assert response.status_code == 200
                assert response.json()["text"] == "recovered"
                assert (
                    await client.get("/health", headers={"Authorization": "Bearer r2!token"})
                ).json()["busy"] is False

    asyncio.run(scenario())
    assert calls == [320]
    assert "r2!token" not in caplog.text
    assert application.state.worker.residency["state"] == "closed"


@pytest.mark.parametrize("rate", [8000, 16000, 48000])
def test_finite_fractional_http_cap_rejects_one_extra_frame_and_recovers(rate):
    calls = []

    class ASR:
        def transcribe(self, audio, ctx=None):
            calls.append(len(audio))
            return Transcript("bounded")

    pipeline = Pipeline(ASR(), options=PipelineOptions(device="cpu", fusion="none"))
    with TestClient(create_app(pipeline, max_duration_seconds=0.01)) as client:
        for output in ["json", "plain", "annotated"]:
            response = client.post(
                f"/transcribe?output={output}&max_duration_seconds=nan",
                content=wav(rate // 100 + 1, rate),
                headers={"Content-Type": "audio/wav"},
            )
            assert response.status_code == 422
            assert calls == []
            assert client.get("/health").json()["busy"] is False
        accepted = client.post(
            "/transcribe", content=wav(rate // 100, rate), headers={"Content-Type": "audio/wav"}
        )
        assert accepted.status_code == 200
        assert calls == [160]


@pytest.mark.parametrize("command", ["serve", "desktop"])
@pytest.mark.parametrize("seconds", ["1e309", "-1e309", "1e-999", "-0.0"])
def test_cli_numeric_overflow_underflow_and_signed_zero_fail_closed(command, seconds, capsys):
    assert cli([command, f"--max-seconds={seconds}"]) == 2
    assert "finite and positive" in capsys.readouterr().err
