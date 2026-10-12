"""Event/sequence-based regression tests; no OS clipboard, models, keys or network."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from contextvoice.app.clipboard import ClipboardUnavailable, HookClipboard, WindowsClipboard
from contextvoice.app.desktop import ClipboardPaster, FocusTarget, PushToTalk
from contextvoice.app.worker import PipelineWorker


class ClipboardAPI:
    """Lock and sequence behavior at the native API boundary, with text in memory."""

    def __init__(self, text="previous", formats=None):
        self.text = text
        self.revision = 1
        self.available_formats = formats if formats is not None else ({13} if text else set())
        self.lock = threading.RLock()
        self.events = []
        self.on_read = lambda: None
        self.on_write = lambda: None
        self.busy = False

    def create_window(self):
        self.events.append("create")
        return 123

    def destroy_window(self, window):
        assert window == 123
        self.events.append("destroy")

    def open(self, window):
        assert window == 123
        if self.busy:
            return False
        self.lock.acquire()
        self.events.append("open")
        return True

    def close(self):
        self.events.append("close")
        self.lock.release()

    def sequence(self):
        return self.revision

    def formats(self):
        assert self.lock._is_owned()
        return self.available_formats

    def read_text(self):
        assert self.lock._is_owned()
        self.on_read()
        return self.text

    def write_text(self, text):
        assert self.lock._is_owned()
        self.text = text
        self.revision += 1
        self.available_formats = {13} if text is not None else set()
        self.events.append(("write", text))
        self.on_write()

    def external_write(self, text):
        with self.lock:
            self.text = text
            self.revision += 1


def paster_for(api, **kwargs):
    target = FocusTarget(1, 2)
    return target, ClipboardPaster(
        clipboard=WindowsClipboard(api),
        foreground=lambda: target,
        paste_keys=lambda: None,
        wait_seconds=0,
        **kwargs,
    )


@pytest.mark.parametrize(
    "abort", ["window", "control", "modifier", "shutdown", "guard_error", "key_error"]
)
def test_native_aborted_delivery_restores_text_and_releases_handles(abort):
    api = ClipboardAPI()
    current = [FocusTarget(1, 2)]
    cancelled = threading.Event()
    pasted = []
    modifiers = [True]

    def wrote():
        if abort == "window":
            current[0] = FocusTarget(3, 2)
        elif abort == "control":
            current[0] = FocusTarget(1, 4)
        elif abort == "modifier":
            modifiers[0] = False
        elif abort == "shutdown":
            cancelled.set()

    def foreground():
        if abort == "guard_error" and api.text == "transcript":
            raise RuntimeError("focus failed")
        return current[0]

    def keys():
        if abort == "key_error":
            raise RuntimeError("keys failed")
        pasted.append(True)

    api.on_write = wrote
    paster = ClipboardPaster(
        clipboard=WindowsClipboard(api),
        foreground=foreground,
        keys_released=lambda: modifiers[0],
        paste_keys=keys,
        wait_seconds=0,
    )
    if abort in {"guard_error", "key_error"}:
        with pytest.raises(RuntimeError):
            paster.deliver("transcript", FocusTarget(1, 2), cancel_event=cancelled)
    else:
        assert not paster.deliver("transcript", FocusTarget(1, 2), cancel_event=cancelled)
    assert api.text == "previous"
    assert pasted == []
    assert api.events.count("create") == api.events.count("destroy") == 2
    assert api.events.count("open") == api.events.count("close") == 2


@pytest.mark.parametrize("external_text", ["external user's data", "transcript"])
def test_native_abort_does_not_replace_external_clipboard_even_if_text_is_identical(external_text):
    api = ClipboardAPI()
    current = [FocusTarget(1, 2)]

    def foreground():
        if api.text == "transcript":
            api.external_write(external_text)
            current[0] = FocusTarget(9, 9)
        return current[0]

    paster = ClipboardPaster(
        clipboard=WindowsClipboard(api),
        foreground=foreground,
        paste_keys=lambda: pytest.fail("must not paste"),
        wait_seconds=0,
    )
    assert not paster.deliver("transcript", FocusTarget(1, 2))
    assert api.text == external_text
    assert [event for event in api.events if isinstance(event, tuple)] == [("write", "transcript")]


def test_native_external_clipboard_change_skips_paste_even_with_unchanged_focus():
    api = ClipboardAPI()
    target, paster = paster_for(api)
    pasted = []
    paster.paste_keys = lambda: pasted.append(True)
    checks = 0

    def foreground():
        nonlocal checks
        checks += 1
        if checks == 3:
            api.external_write("external")
        return target

    paster.foreground = foreground
    assert not paster.deliver("transcript", target)
    assert api.text == "external" and pasted == []


@pytest.mark.parametrize("previous", [None, "", "plain text 🦊\nsecond line"])
def test_native_snapshot_restores_empty_and_unicode_text(previous):
    api = ClipboardAPI(previous, formats=set() if previous is None else {13})
    clipboard = WindowsClipboard(api)
    change = clipboard.replace("transcript")
    assert clipboard.rollback(change)
    assert api.text == previous


def test_native_success_leaves_transcript_without_rollback():
    api = ClipboardAPI()
    target, paster = paster_for(api)
    assert paster.deliver("transcript", target)
    assert api.text == "transcript"
    assert api.events.count("open") == 1


@pytest.mark.parametrize("formats", [{13, 49300}, {2}, {15}])
def test_native_rich_or_nontext_clipboard_is_refused_before_mutation(formats):
    api = ClipboardAPI(formats=formats)
    target, paster = paster_for(api)
    assert not paster.deliver("transcript", target)
    assert api.text == "previous"
    assert not any(isinstance(event, tuple) for event in api.events)
    assert api.events == ["create", "open", "close", "destroy"]


def test_native_busy_or_unreadable_clipboard_is_refused_before_mutation():
    api = ClipboardAPI()
    target, paster = paster_for(api)
    api.busy = True
    assert not paster.deliver("transcript", target)
    assert api.events == ["create", "destroy"]
    api.busy = False
    api.on_read = lambda: (_ for _ in ()).throw(ClipboardUnavailable("unreadable"))
    assert not paster.deliver("transcript", target)
    assert api.text == "previous"
    assert api.events[-4:] == ["create", "open", "close", "destroy"]


def test_shutdown_during_clipboard_snapshot_never_writes():
    api = ClipboardAPI()
    cancelled = threading.Event()
    api.on_read = cancelled.set
    target, paster = paster_for(api)
    assert not paster.deliver("transcript", target, cancel_event=cancelled)
    assert api.text == "previous"


def test_native_failed_write_restores_under_same_lock():
    api = ClipboardAPI()

    def failure():
        api.on_write = lambda: None
        raise ClipboardUnavailable("failed after mutation")

    api.on_write = failure
    target, paster = paster_for(api)
    assert not paster.deliver("transcript", target)
    assert api.text == "previous"
    assert api.events.count("open") == 1


def test_native_rollback_owns_lock_until_restore_finishes():
    api = ClipboardAPI()
    clipboard = WindowsClipboard(api)
    change = clipboard.replace("transcript")
    restoring, external_attempt, finish_restore = (threading.Event() for _ in range(3))

    def pause_restore():
        restoring.set()
        assert finish_restore.wait(3)

    api.on_write = pause_restore
    restored = []
    restore_thread = threading.Thread(target=lambda: restored.append(clipboard.rollback(change)))
    restore_thread.start()
    assert restoring.wait(2)

    def external():
        external_attempt.set()
        api.external_write("external")

    external_thread = threading.Thread(target=external)
    external_thread.start()
    try:
        assert external_attempt.wait(2)
        assert api.text == "previous"
    finally:
        finish_restore.set()
        restore_thread.join(3)
        external_thread.join(3)
    assert not restore_thread.is_alive() and not external_thread.is_alive()
    assert restored == [True] and api.text == "external"


def test_injected_sequence_token_protects_same_text_external_write_during_copy():
    state = ["previous", 1]

    def copy(text):
        state[:] = [text, state[1] + 1]
        owned_sequence = state[1]
        state[1] += 1  # Another writer writes identical text before the copy hook returns.
        return owned_sequence

    clipboard = HookClipboard(copy, lambda: state[0], lambda: state[1])
    change = clipboard.replace("transcript")
    assert not clipboard.rollback(change)
    assert state == ["transcript", 3]


@pytest.mark.parametrize("value", [b"rich data", None])
def test_injected_nontext_snapshot_is_refused_without_copy(value):
    paster = ClipboardPaster(
        copy=lambda _: pytest.fail("no copy"),
        read=lambda: value,
        foreground=lambda: FocusTarget(1, 2),
        paste_keys=lambda: None,
    )
    assert not paster.deliver("text", FocusTarget(1, 2))


def test_shutdown_during_modifier_wait_ends_without_key_release(audio):
    waiting = threading.Event()
    target = FocusTarget(1, 2)

    def held():
        waiting.set()
        return False

    recorder = SimpleNamespace(start=lambda: None, stop=lambda: (audio, 16000))
    controller = PushToTalk(
        recorder,
        lambda *args: "text",
        foreground=lambda: target,
        paster=ClipboardPaster(
            foreground=lambda: target,
            keys_released=held,
            wait_seconds=60,
            copy=lambda _: pytest.fail("no copy"),
            paste_keys=lambda: pytest.fail("no paste"),
        ),
        on_result=lambda _: None,
        on_status=lambda _: None,
    )
    assert controller.press() and controller.release()
    closer = threading.Thread(target=controller.close)
    try:
        assert waiting.wait(2)
    finally:
        closer.start()
        closer.join(2)
    assert not closer.is_alive() and controller.state == "closed"


@pytest.mark.parametrize("fail", [False, True])
def test_many_cancellations_drain_native_job_and_preserve_model_thread(fail):
    async def experiment():
        started, release = threading.Event(), threading.Event()
        events = []
        loop_errors = []
        asyncio.get_running_loop().set_exception_handler(
            lambda loop, context: loop_errors.append(context)
        )

        class Pipeline:
            def run(self):
                events.append(("run", threading.get_ident()))
                started.set()
                assert release.wait(3)
                if fail:
                    raise RuntimeError("native failure")
                return "done"

            def close(self):
                events.append(("close", threading.get_ident()))

        worker = PipelineWorker(Pipeline())
        task = asyncio.create_task(worker.acall("run"))
        try:
            assert await asyncio.to_thread(started.wait, 2)
            for _ in range(20):
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
            worker.close()
        assert [name for name, _ in events] == ["run", "close"]
        assert len({thread for _, thread in events}) == 1
        assert loop_errors == []

    asyncio.run(experiment())
