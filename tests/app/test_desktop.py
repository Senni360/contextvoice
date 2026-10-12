from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from contextvoice.app.desktop import (
    ClipboardPaster,
    FocusTarget,
    PushToTalk,
    RemoteTranscriber,
    windows_modifiers_released,
)
from contextvoice.app.pipeline import PipelineError


class Recorder:
    def __init__(self, audio):
        self.audio = audio
        self.started = 0
        self.stopped = 0
        self.closed = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1
        return self.audio, 16000

    def close(self):
        self.closed += 1


def test_default_desktop_never_touches_focus_clipboard_or_keyboard(pipeline, audio):
    recorder = Recorder(audio)
    output = []
    controller = PushToTalk(
        recorder,
        pipeline.transcribe,
        on_result=output.append,
        foreground=lambda: pytest.fail("no OS access without paste"),
        on_status=lambda text: None,
    )
    try:
        assert controller.press()
        assert not controller.press()
        assert controller.release()
        assert not controller.release()
        controller.wait(5)
        assert output == ["rename use state"]
        assert controller.state == "idle"
        assert (recorder.started, recorder.stopped) == (1, 1)
    finally:
        controller.close()


def test_explicit_paste_uses_only_injected_os_mocks(pipeline, audio):
    target = FocusTarget(1, 2)
    copied = []
    keys = []
    paster = ClipboardPaster(
        foreground=lambda: target, copy=copied.append, paste_keys=lambda: keys.append("ctrl+v")
    )
    controller = PushToTalk(
        Recorder(audio),
        pipeline.transcribe,
        foreground=lambda: target,
        paster=paster,
        on_result=lambda text: None,
        on_status=lambda text: None,
    )
    try:
        controller.press()
        controller.release()
        controller.wait(5)
    finally:
        controller.close()
    assert copied == ["rename use state"]
    assert keys == ["ctrl+v"]


@pytest.mark.parametrize(
    "current,keys_released,text,target",
    [
        (FocusTarget(2, 2), True, "text", FocusTarget(1, 2)),
        (FocusTarget(1, 3), True, "text", FocusTarget(1, 2)),
        (FocusTarget(1, 2), False, "text", FocusTarget(1, 2)),
        (FocusTarget(1, 2), True, "   ", FocusTarget(1, 2)),
        (None, True, "text", None),
    ],
)
def test_unsafe_paste_is_skipped_without_clipboard_writes(current, keys_released, text, target):
    paster = ClipboardPaster(
        foreground=lambda: current,
        keys_released=lambda: keys_released,
        copy=lambda text: pytest.fail("must not copy"),
        paste_keys=lambda: pytest.fail("must not paste"),
        wait_seconds=0,
    )
    assert not paster.deliver(text, target)


def test_focus_changes_between_copy_and_keys_skip_paste():
    target = FocusTarget(1, 2)
    current = [target]

    def copy(text):
        current[0] = FocusTarget(3, 4)

    paster = ClipboardPaster(
        foreground=lambda: current[0],
        copy=copy,
        paste_keys=lambda: pytest.fail("focus moved; must not paste"),
    )
    assert not paster.deliver("text", target)


def test_shutdown_cancels_recording_without_transcribing(audio):
    recorder = Recorder(audio)
    controller = PushToTalk(
        recorder, lambda *args: pytest.fail("must not transcribe"), on_status=lambda text: None
    )
    controller.press()
    controller.close()
    assert controller.state == "closed"
    assert recorder.closed == 1
    assert not controller.press()


def test_empty_audio_is_not_transcribed_or_pasted():
    controller = PushToTalk(
        Recorder(np.array([], dtype=np.float32)),
        lambda *args: pytest.fail("must not transcribe"),
        on_status=lambda text: None,
    )
    try:
        controller.press()
        controller.release()
        controller.wait(5)
        assert controller.state == "idle"
    finally:
        controller.close()


def test_transcription_failure_never_pastes(audio):
    statuses = []

    def fail(*args):
        raise RuntimeError("secret provider detail")

    controller = PushToTalk(
        Recorder(audio),
        fail,
        on_status=statuses.append,
        paster=ClipboardPaster(copy=lambda text: pytest.fail("must not copy")),
    )
    try:
        controller.press()
        controller.release()
        controller.wait(5)
    finally:
        controller.close()
    assert "nothing pasted" in statuses[-1]
    assert "secret" not in statuses[-1]


def test_max_duration_auto_finishes_once(audio):
    finished = threading.Event()
    recorder = Recorder(audio)
    controller = PushToTalk(
        recorder,
        lambda *args: "done",
        on_result=lambda text: finished.set(),
        on_status=lambda text: None,
        max_seconds=0.02,
    )
    try:
        controller.press()
        assert finished.wait(5)
        controller.wait(5)
        assert recorder.stopped == 1
        assert not controller.release()
    finally:
        controller.close()


def test_remote_client_requires_explicit_network_opt_in():
    with pytest.raises(PipelineError, match="--allow-remote"):
        RemoteTranscriber("https://remote.example")
    with pytest.raises(PipelineError):
        RemoteTranscriber("http://secret@localhost")
    RemoteTranscriber("http://127.0.0.1:8765")
    RemoteTranscriber("https://remote.example", allow_remote=True)


def test_remote_audio_request_is_offline_and_disables_redirects(monkeypatch, audio):
    import httpx

    seen = []

    def post(url, **kwargs):
        seen.append((url, kwargs))
        return httpx.Response(200, text="rename useState")

    monkeypatch.setattr(httpx, "post", post)
    client = RemoteTranscriber("http://127.0.0.1:8765", repo="repo", markdown=["PLAN.md"])
    assert client(audio, 16000) == "rename useState"
    url, kwargs = seen[0]
    assert url.endswith("/transcribe")
    assert kwargs["content"].startswith(b"RIFF")
    assert kwargs["follow_redirects"] is False
    assert ("markdown", "PLAN.md") in kwargs["params"]


@pytest.mark.parametrize("held,released", [(set(), True), ({0x11}, False), ({0x5C}, False)])
def test_physical_modifier_guard_uses_only_mocked_windows_api(monkeypatch, held, released):
    import ctypes

    import contextvoice.app.desktop as module

    def get_state(key):
        return 0x8000 if key in held else 0

    monkeypatch.setattr(module.sys, "platform", "win32")
    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(user32=SimpleNamespace(GetAsyncKeyState=get_state)),
        raising=False,
    )
    assert windows_modifiers_released() is released
