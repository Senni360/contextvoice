"""Event-coordinated delivery races with injected recorder/clipboard/keys."""

import threading
from types import SimpleNamespace

import pytest


def recorder(audio):
    return SimpleNamespace(start=lambda: None, stop=lambda: (audio, 16000), close=lambda: None)


def test_close_during_recorder_start_serializes_and_never_submits_audio(app_under_review, audio):
    module = app_under_review.desktop
    starting, finish_start, close_attempt = (threading.Event() for _ in range(3))
    events = []

    def start():
        starting.set()
        assert finish_start.wait(3)
        events.append("started")

    rec = SimpleNamespace(start=start, close=lambda: events.append("closed"))
    ptt = module.PushToTalk(rec, lambda *args: pytest.fail("no inference"), on_status=lambda _: None)
    presser = threading.Thread(target=ptt.press)
    presser.start()
    assert starting.wait(2)

    def close():
        close_attempt.set()
        ptt.close()

    closer = threading.Thread(target=close)
    closer.start()
    try:
        assert close_attempt.wait(2)
    finally:
        finish_start.set()
        presser.join(3)
        closer.join(3)
    assert not presser.is_alive() and not closer.is_alive()
    assert events == ["started", "closed"]
    assert ptt.state == "closed"
    assert not ptt.release() and not ptt.press()


def test_close_during_inference_suppresses_result_and_clipboard(app_under_review, audio):
    module = app_under_review.desktop
    entered, release, closing = (threading.Event() for _ in range(3))
    results, copied, pasted = [], [], []
    target = module.FocusTarget(1, 2)

    def infer(*args):
        entered.set()
        assert release.wait(3)
        return "late result"

    ptt = module.PushToTalk(
        recorder(audio), infer, foreground=lambda: target,
        paster=module.ClipboardPaster(foreground=lambda: target, copy=copied.append,
                                     paste_keys=lambda: pasted.append(True)),
        on_result=results.append, on_status=lambda _: None,
    )
    # Observe shutdown after _closed is set; avoid timing sleeps.
    original = ptt._executor.shutdown
    def shutdown(*args, **kwargs):
        closing.set()
        return original(*args, **kwargs)
    ptt._executor.shutdown = shutdown
    assert ptt.press() and ptt.release()
    assert entered.wait(2)
    closer = threading.Thread(target=ptt.close)
    closer.start()
    try:
        assert closing.wait(2)
    finally:
        release.set()
        closer.join(3)
    assert not closer.is_alive()
    assert ptt.state == "closed"
    assert results == copied == pasted == []


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="R1: close waits behind delivery lock; add cancellation event checked during paste")
def test_close_request_during_modifier_wait_must_cancel_pending_paste(app_under_review, audio):
    module = app_under_review.desktop
    waiting, close_attempt, release_keys = (threading.Event() for _ in range(3))
    copied, pasted = [], []
    target = module.FocusTarget(1, 2)

    def keys_released():
        waiting.set()
        assert release_keys.wait(3)
        return True

    ptt = module.PushToTalk(
        recorder(audio), lambda *args: "pending paste", foreground=lambda: target,
        paster=module.ClipboardPaster(foreground=lambda: target, copy=copied.append,
                                     paste_keys=lambda: pasted.append(True), keys_released=keys_released),
        on_result=lambda _: None, on_status=lambda _: None,
    )
    original_lock = ptt._lock

    class ObserveLock:
        def __enter__(self):
            if threading.current_thread().name == "review-close":
                close_attempt.set()
            return original_lock.__enter__()

        def __exit__(self, *args):
            return original_lock.__exit__(*args)

    ptt._lock = ObserveLock()
    assert ptt.press() and ptt.release()
    assert waiting.wait(2)
    closer = threading.Thread(target=ptt.close, name="review-close")
    closer.start()
    try:
        assert close_attempt.wait(2), "close did not reach its delivery lock"
    finally:
        release_keys.set()
        closer.join(3)
    assert not closer.is_alive()
    assert ptt.state == "closed"
    assert copied == pasted == [], "delivery continued after shutdown was requested"


@pytest.mark.parametrize("change", ["window", "control", "modifier"])
@pytest.mark.xfail(strict=True, raises=AssertionError, reason="R2: aborted delivery overwrites clipboard; conditionally restore previous clipboard")
def test_aborted_after_copy_restores_original_clipboard(app_under_review, change):
    module = app_under_review.desktop
    target = module.FocusTarget(1, 2)
    current = [target]
    keys_up = [True]
    clipboard = ["previous user clipboard"]
    pasted = []

    def copy(text):
        clipboard[0] = text
        if change == "modifier":
            keys_up[0] = False
        else:
            current[0] = module.FocusTarget(3, 2) if change == "window" else module.FocusTarget(1, 4)

    paster = module.ClipboardPaster(
        foreground=lambda: current[0], copy=copy, keys_released=lambda: keys_up[0],
        paste_keys=lambda: pasted.append(True), wait_seconds=0,
    )
    # Existing implementation has no clipboard-read hook. A remedy can use this
    # mock pyperclip facade or add an injected read hook while preserving copy.
    import sys
    from types import ModuleType
    original_module = sys.modules.get("pyperclip")
    fake = ModuleType("pyperclip")
    fake.paste = lambda: clipboard[0]
    fake.copy = copy
    sys.modules["pyperclip"] = fake
    try:
        delivered = paster.deliver("new transcript", target)
    finally:
        if original_module is None:
            sys.modules.pop("pyperclip", None)
        else:
            sys.modules["pyperclip"] = original_module
    assert delivered is False
    assert pasted == []
    assert clipboard == ["previous user clipboard"], "skipped paste still destroyed previous clipboard"


@pytest.mark.parametrize("current,keys_up", [(None, True), ((1, 3), True), ((3, 2), True), ((1, 2), False)])
def test_focus_and_modifier_rejections_never_touch_clipboard(app_under_review, current, keys_up):
    module = app_under_review.desktop
    target = module.FocusTarget(1, 2)
    paster = module.ClipboardPaster(
        foreground=lambda: module.FocusTarget(*current) if current else None,
        keys_released=lambda: keys_up, wait_seconds=0,
        copy=lambda _: pytest.fail("unsafe clipboard access"),
        paste_keys=lambda: pytest.fail("unsafe keyboard access"),
    )
    assert paster.deliver("text", target) is False
