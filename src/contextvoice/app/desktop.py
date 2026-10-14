"""Windows push-to-talk client, with injectable recording and delivery for safe offline tests."""

from __future__ import annotations

import io
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import numpy as np

from contextvoice.types import SAMPLE_RATE

from .clipboard import HookClipboard, WindowsClipboard
from .pipeline import (
    ComponentUnavailable,
    PipelineError,
    PipelineOptions,
    create_pipeline,
    validate_duration_limit,
)


@dataclass(frozen=True)
class FocusTarget:
    window: int
    control: int


def foreground_target() -> FocusTarget | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    class GUIThreadInfo(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("flags", wintypes.DWORD),
            ("hwndActive", wintypes.HWND),
            ("hwndFocus", wintypes.HWND),
            ("hwndCapture", wintypes.HWND),
            ("hwndMenuOwner", wintypes.HWND),
            ("hwndMoveSize", wintypes.HWND),
            ("hwndCaret", wintypes.HWND),
            ("rcCaret", wintypes.RECT),
        ]

    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetGUIThreadInfo.argtypes = [wintypes.DWORD, ctypes.POINTER(GUIThreadInfo)]
    window = user32.GetForegroundWindow()
    if not window:
        return None
    thread_id = user32.GetWindowThreadProcessId(window, None)
    info = GUIThreadInfo(cbSize=ctypes.sizeof(GUIThreadInfo))
    if not user32.GetGUIThreadInfo(thread_id, ctypes.byref(info)) or not info.hwndFocus:
        return None
    return FocusTarget(int(window), int(info.hwndFocus))


def windows_modifiers_released() -> bool:
    """Check physical modifiers too, including keys held before the listener started."""
    if sys.platform != "win32":
        return False
    import ctypes

    get_state = ctypes.windll.user32.GetAsyncKeyState
    get_state.argtypes = [ctypes.c_int]
    get_state.restype = ctypes.c_short
    return all(not get_state(key) & 0x8000 for key in (0x10, 0x11, 0x12, 0x5B, 0x5C))


class ClipboardPaster:
    """No clipboard/key APIs are loaded until explicit paste delivery is requested."""

    def __init__(
        self,
        *,
        foreground: Callable = foreground_target,
        copy: Callable | None = None,
        read: Callable | None = None,
        sequence: Callable | None = None,
        restore: Callable | None = None,
        clipboard: Any = None,
        paste_keys: Callable | None = None,
        keys_released: Callable = lambda: True,
        wait_seconds: float = 1.0,
    ) -> None:
        self.foreground = foreground
        self.copy = copy
        self.read = read
        self.sequence = sequence
        self.restore = restore
        self.clipboard = clipboard
        self.paste_keys = paste_keys
        self.keys_released = keys_released
        self.wait_seconds = wait_seconds

    def deliver(
        self, text: str, target: FocusTarget | None, *, cancel_event: threading.Event | None = None
    ) -> bool:
        cancelled = cancel_event.is_set if cancel_event is not None else lambda: False
        if cancelled() or not text.strip() or target is None:
            return False
        deadline = time.monotonic() + self.wait_seconds
        while not cancelled() and not self.keys_released() and time.monotonic() < deadline:
            time.sleep(0.01)
        if cancelled() or not self.keys_released() or self.foreground() != target or cancelled():
            return False
        if self.clipboard is None:
            if self.copy is None:
                self.clipboard = WindowsClipboard()
            else:
                # Pair an explicitly injected pyperclip.copy with its already
                # loaded reader (including read-only review facades). Arbitrary
                # copy-only test hooks must never read the real OS clipboard.
                backend = sys.modules.get("pyperclip")
                read = self.read
                if read is None and backend and self.copy is getattr(backend, "copy", None):
                    read = backend.paste
                self.clipboard = HookClipboard(self.copy, read, self.sequence, self.restore)
        if self.paste_keys is None:
            from pynput.keyboard import Controller, Key

            keyboard = Controller()

            def paste_keys():
                with keyboard.pressed(Key.ctrl):
                    keyboard.press("v")
                    keyboard.release("v")

            self.paste_keys = paste_keys
        # Check again after importing UI dependencies and immediately before touching the clipboard.
        if self.foreground() != target or not self.keys_released() or cancelled():
            return False
        try:
            change = self.clipboard.replace(text, cancelled=cancelled)
        except Exception:  # noqa: BLE001 - unreadable/non-text clipboard must remain untouched
            return False
        delivered = False
        try:
            if (
                self.foreground() != target
                or not self.keys_released()
                or cancelled()
                or not self.clipboard.owns(change)
                or cancelled()
            ):
                return False
            self.paste_keys()
            delivered = True
            return True
        finally:
            if not delivered:
                try:
                    self.clipboard.rollback(change)
                except Exception:  # noqa: BLE001, S110 - unavailable clipboard: skip unsafe retry
                    pass


class MicrophoneRecorder:
    def __init__(self, *, device: str | int | None = None, max_seconds: float = 30, on_audio=None) -> None:
        validate_duration_limit(max_seconds, name="max_seconds")
        self.device = device
        self.max_frames = int(max_seconds * SAMPLE_RATE)
        self.stream: Any = None
        self.frames = 0
        self.chunks: list[np.ndarray] = []
        self.error: str | None = None
        self.on_audio = on_audio

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise ComponentUnavailable("Desktop recording requires sounddevice.") from exc
        self.chunks = []
        self.frames = 0
        self.error = None

        def callback(indata, frames, timing, status):
            if status:
                self.error = "Microphone reported an overflow or device error; recording discarded"
            remaining = self.max_frames - self.frames
            if remaining > 0:
                chunk = indata[:remaining, 0].copy()
                self.chunks.append(chunk)
                self.frames += len(chunk)
                if self.on_audio is not None:
                    try:
                        self.on_audio(chunk)
                    except Exception:
                        self.error = "Incremental audio queue failed; recording discarded"

        self.stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=callback,
        )
        try:
            self.stream.start()
        except Exception:
            self.stream.close()
            self.stream = None
            raise

    def stop(self) -> tuple[np.ndarray, int]:
        self.close()
        if self.error:
            raise PipelineError(self.error)
        return (
            np.concatenate(self.chunks) if self.chunks else np.empty(0, dtype=np.float32),
            SAMPLE_RATE,
        )

    def close(self) -> None:
        if self.stream is not None:
            stream, self.stream = self.stream, None
            try:
                stream.stop()
            finally:
                stream.close()


class PushToTalk:
    """One outstanding recording/job at a time. Tests inject every OS-facing service."""

    def __init__(
        self,
        recorder: Any,
        transcribe: Callable,
        *,
        foreground: Callable = foreground_target,
        paster: ClipboardPaster | None = None,
        on_result: Callable = print,
        on_status: Callable = lambda text: print(text, file=sys.stderr),
        max_seconds: float = 30,
        output: str = "plain",
        include_system_note: bool = False,
        before_record: Callable | None = None,
    ) -> None:
        validate_duration_limit(max_seconds, name="max_seconds")
        _validate_output(output, include_system_note)
        self.recorder = recorder
        self.transcribe = transcribe
        self.foreground = foreground
        self.paster = paster
        self.on_result = on_result
        self.on_status = on_status
        self.max_seconds = max_seconds
        self.output = output
        self.include_system_note = include_system_note
        self.before_record = before_record
        self.state = "idle"
        self.target: FocusTarget | None = None
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="contextvoice-ptt")
        self._timer: threading.Timer | None = None
        self._future: Future | None = None
        self._closed = False
        self._closing = threading.Event()

    def press(self) -> bool:
        with self._lock:
            if self._closing.is_set() or self._closed or self.state != "idle":
                return False
            self.target = self.foreground() if self.paster else None
            try:
                if self.before_record:
                    self.before_record()
                self.recorder.start()
            except PipelineError as exc:
                self.on_status(str(exc))
                return False
            except Exception:  # noqa: BLE001 - isolate microphone backend failures
                self.on_status("Microphone could not start; check input-device settings.")
                return False
            self.state = "recording"
            self._timer = threading.Timer(self.max_seconds, self.release)
            self._timer.daemon = True
            self._timer.start()
            self.on_status("Recording… release the hotkey to transcribe.")
            return True

    def release(self) -> bool:
        with self._lock:
            if self._closing.is_set() or self._closed or self.state != "recording":
                return False
            if self._timer:
                self._timer.cancel()
            self.state = "transcribing"
            target = self.target
            self._future = self._executor.submit(self._finish, target)
            return True

    def _finish(self, target: FocusTarget | None) -> None:
        try:
            audio, sample_rate = self.recorder.stop()
            if not audio.size:
                self.on_status("Recording was empty; nothing sent.")
                return
            with self._lock:
                if self._closing.is_set() or self._closed:
                    return
            result = self.transcribe(audio, sample_rate)
            if callable(getattr(result, "format", None)) and not isinstance(result, str):
                text = result.format(self.output)
            else:
                text = result.text if hasattr(result, "text") else str(result)
            if self.include_system_note and text.strip():
                if self.output == "agent":
                    from contextvoice.resolve.agent_output import AGENT_INSTRUCTION as note
                else:
                    from contextvoice.resolve import RICH_SYSTEM_NOTE as note
                if not text.startswith(note.rstrip()):
                    text = note.rstrip() + "\n\n" + text
            with self._lock:
                if self._closing.is_set() or self._closed:
                    return
                self.on_result(text)
                if self.paster and not self.paster.deliver(
                    text, target, cancel_event=self._closing
                ):
                    self.on_status(
                        "Paste skipped: shutdown, changed focus, held keys, empty text, "
                        "or unavailable clipboard."
                    )
        except PipelineError as exc:
            self.on_status(f"Transcription unavailable: {exc}; nothing pasted.")
        except Exception:  # noqa: BLE001 - preserve listener and avoid unsafe delivery after any failure
            self.on_status(
                "Recording/transcription failed; nothing pasted. Check selected engine and microphone."
            )
        finally:
            with self._lock:
                self.state = "idle" if not self._closed else "closed"

    def wait(self, timeout: float = 120) -> None:
        future = self._future
        if future:
            future.result(timeout=timeout)

    def close(self) -> None:
        # Delivery holds _lock across its modifier wait. Publish shutdown before
        # acquiring it so an in-progress delivery can observe the request.
        self._closing.set()
        with self._lock:
            self._closed = True
            if self._timer:
                self._timer.cancel()
            if self.state == "recording":
                self.recorder.close()
            self.state = "closed"
        self._executor.shutdown(wait=True, cancel_futures=True)


def _validate_output(output: str, include_system_note: bool = False) -> None:
    if output not in {"plain", "annotated", "raw", "corrected", "agent"}:
        raise PipelineError("Desktop output must be plain, annotated, raw, corrected, or agent")
    if include_system_note and output not in {"annotated", "agent"}:
        raise PipelineError("--include-system-note requires --output annotated or agent")


class RemoteTranscriber:
    def __init__(
        self,
        base_url: str,
        *,
        repo: str | None = None,
        markdown: list[str] | None = None,
        chat: str | None = None,
        token: str | None = None,
        allow_remote: bool = False,
        output: str = "plain",
        follow_t3: bool = False,
        t3_thread: str | None = None,
        context_ranking: str = "none",
        context_top_k: int = 64,
    ) -> None:
        _validate_output(output)
        from .server import LiveT3Context

        live = LiveT3Context(
            follow_t3=follow_t3,
            thread_id=t3_thread,
            context_ranking=context_ranking,
            context_top_k=context_top_k,
        )
        parsed = urlparse(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
        ):
            raise PipelineError("server-url must be an HTTP(S) URL without credentials")
        if parsed.hostname not in {"127.0.0.1", "localhost", "::1"} and not allow_remote:
            raise PipelineError(
                "Remote server requires explicit --allow-remote; audio and context will leave this machine"
            )
        self.url = base_url.rstrip("/") + "/transcribe"
        self.output = output
        self.params = [("output", output)]
        if repo:
            self.params.append(("repo", repo))
        self.params.extend(("markdown", path) for path in markdown or [])
        if chat:
            self.params.append(("chat", chat))
        if live.enabled:
            self.params.append(("follow_t3", "true"))
            self.params.append(("context_ranking", context_ranking))
            self.params.append(("context_top_k", str(context_top_k)))
        if t3_thread is not None:
            self.params.append(("t3_thread", t3_thread))
        self.token = token

    def prepare(self):
        """Ask the server to prepare this selection before recording, without waiting."""
        import httpx

        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        response = httpx.post(
            self.url.rsplit("/", 1)[0] + "/context/refresh",
            params=[(key, value) for key, value in self.params if key != "output"],
            headers=headers,
            timeout=5,
            follow_redirects=False,
        )
        if not 200 <= response.status_code < 300:
            raise PipelineError(f"Context preparation server returned HTTP {response.status_code}")
        return response.json()

    def __call__(self, audio: np.ndarray, sample_rate: int) -> str:
        import httpx
        import soundfile as sf

        body = io.BytesIO()
        sf.write(body, audio, sample_rate, format="WAV", subtype="PCM_16")
        headers = {"Content-Type": "audio/wav"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        # Redirects could send audio or credentials to an unintended server.
        response = httpx.post(
            self.url,
            params=self.params,
            content=body.getvalue(),
            headers=headers,
            timeout=120,
            follow_redirects=False,
        )
        if not 200 <= response.status_code < 300:
            raise PipelineError(f"Transcription server returned HTTP {response.status_code}")
        if response.headers.get("content-type", "").split(";", 1)[0].lower() == "application/json":
            try:
                payload = response.json()
                text = (
                    payload.get("text", payload.get("plain"))
                    if self.output == "plain"
                    else payload.get(self.output)
                )
            except (ValueError, AttributeError) as exc:
                raise PipelineError("Transcription server returned invalid JSON") from exc
            if not isinstance(text, str):
                raise PipelineError(f"Transcription server omitted the {self.output} output field")
            return text
        return response.text


def run_desktop(
    *,
    options: PipelineOptions | None = None,
    repo: str | None = None,
    markdown: list[str] | None = None,
    chat: str | None = None,
    hotkey: str = "<ctrl>+<alt>+<space>",
    paste: bool = False,
    max_seconds: float = 30,
    input_device: str | None = None,
    server_url: str | None = None,
    token: str | None = None,
    allow_remote: bool = False,
    output: str = "plain",
    include_system_note: bool = False,
    follow_t3: bool = False,
    t3_thread: str | None = None,
    warmup: bool = False,
    context_ranking: str = "none",
    context_top_k: int = 64,
    t3_context_max_age: float = 30.0,
    t3_context_refresh_interval: float = 5.0,
) -> None:
    _validate_output(output, include_system_note)
    validate_duration_limit(max_seconds, name="max-seconds")
    from .server import LiveT3Context, PreparedT3Context

    live = LiveT3Context(
        follow_t3=follow_t3,
        thread_id=t3_thread,
        context_ranking=context_ranking,
        context_top_k=context_top_k,
    )
    if server_url and options and options.keep_model_loaded:
        raise PipelineError("With --server-url, enable --warm-model on contextvoice serve instead.")
    if options and options.incremental_asr and not server_url:
        raise PipelineError("Incremental desktop recording requires a local --server-url running --incremental-asr")
    if options and options.incremental_asr and (markdown or chat):
        raise PipelineError("Incremental desktop context supports --repo or prior T3 selection")
    if server_url and warmup:
        raise PipelineError("With --server-url, enable --warmup on contextvoice serve instead.")
    if warmup and not (options and options.keep_model_loaded):
        raise PipelineError("--warmup requires --warm-model / keep_model_loaded=true")
    if sys.platform != "win32":
        raise PipelineError("The desktop hotkey/paste client currently supports Windows only")
    try:
        from pynput import keyboard
    except ImportError as exc:
        raise ComponentUnavailable("Desktop hotkeys require pynput.") from exc
    try:
        required = set(keyboard.HotKey.parse(hotkey))
    except ValueError as exc:
        raise PipelineError("Invalid hotkey; example: <ctrl>+<alt>+<space>") from exc
    if not required:
        raise PipelineError("Hotkey must contain at least one key")
    device: str | int | None = input_device
    if input_device and input_device.isdecimal():
        device = int(input_device)
    pipeline = None if server_url else create_pipeline(options)
    from .worker import PipelineWorker

    worker = PipelineWorker(pipeline) if pipeline else None
    prepared = None
    before_record = None
    if server_url:
        transcribe = RemoteTranscriber(
            server_url,
            repo=repo,
            markdown=markdown,
            chat=chat,
            token=token,
            allow_remote=allow_remote,
            output=output,
            follow_t3=follow_t3,
            t3_thread=t3_thread,
            context_ranking=context_ranking,
            context_top_k=context_top_k,
        )
        if live.enabled:
            try:
                status = transcribe.prepare()
                print(
                    f"T3 background preparation: {status.get('context_metadata', {}).get('status', 'accepted')}; retry recording when ready.",
                    file=sys.stderr,
                )
            except Exception:  # noqa: BLE001 - no server payloads or credentials
                print(
                    "T3 background preparation request failed; check server availability before recording.",
                    file=sys.stderr,
                )
    else:
        # Prepare before listening; repeated clips reuse context up to its age bound.
        try:
            if warmup:
                if not callable(getattr(pipeline, "warmup", None)):
                    raise ComponentUnavailable("Startup warmup requires Pipeline.warmup().")
                worker.call("warmup", repo=repo, markdown=markdown, chat=chat)
            if not live.enabled:
                worker.call("prepare_context", repo=repo, markdown=markdown, chat=chat)
            else:
                prepared = PreparedT3Context(
                    pipeline,
                    worker,
                    live=live,
                    max_age=t3_context_max_age,
                    refresh_interval=t3_context_refresh_interval,
                )
                key = prepared.key(repo=repo, markdown=markdown, chat=chat)
                prepared.start(key)

                def before_record():
                    prepared.consume(key)
        except BaseException:
            try:
                if prepared:
                    prepared.close()
                worker.close()
            finally:
                live.close()
            raise

        def transcribe(audio, sr):
            kwargs = {}
            if live.enabled:
                bundle, metadata = prepared.consume(key)
                kwargs["ctx"] = bundle
                print(
                    f"T3 context: {metadata['thread_id']} ({metadata['selection']}), age {metadata['age_seconds']}s; "
                    "UI-active composer is not verified.",
                    file=sys.stderr,
                )
            return worker.call(
                "transcribe", audio, sr, repo=repo, markdown=markdown, chat=chat, **kwargs
            )

    pressed: set[Any] = set()
    pressed_lock = threading.Lock()
    chord_active = False

    def keys_released():
        with pressed_lock:
            # Canonical tracking collapses left/right modifiers; verify physical state too.
            return not pressed and windows_modifiers_released()

    recorder = MicrophoneRecorder(device=device, max_seconds=max_seconds)
    if options and options.incremental_asr:
        from .desktop_stream import StreamingMicrophone
        recorder = StreamingMicrophone(recorder, transcribe)
        transcribe = lambda audio, sample_rate: recorder.result
    controller = PushToTalk(
        recorder,
        transcribe,
        paster=ClipboardPaster(keys_released=keys_released) if paste else None,
        max_seconds=max_seconds,
        output=output,
        include_system_note=include_system_note,
        before_record=before_record,
    )

    def on_press(key):
        nonlocal chord_active
        with pressed_lock:
            pressed.add(listener.canonical(key))
            active = required <= pressed
            activated = active and not chord_active
            chord_active = active
        if activated:
            controller.press()

    def on_release(key):
        nonlocal chord_active
        canonical = listener.canonical(key)
        with pressed_lock:
            pressed.discard(canonical)
            chord_active = required <= pressed
        if canonical in required:
            controller.release()

    print(
        f"ContextVoice: hold {hotkey}; Ctrl+C to quit. "
        f"{'Paste enabled for the original focus.' if paste else 'Results print here; use --paste to enable delivery.'}",
        file=sys.stderr,
    )
    if live.enabled:
        print(
            "T3 background preparation enabled; recordings require fresh prepared context. Focus the intended T3 composer before recording; "
            "use --t3-thread to bind context to its thread. Delivery uses the original focus "
            "and never sends Enter.",
            file=sys.stderr,
        )
    listener = None
    try:
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        with listener:
            listener.join()
    finally:
        try:
            if listener:
                listener.stop()
        finally:
            try:
                controller.close()
            finally:
                if worker:
                    try:
                        try:
                            if prepared:
                                prepared.close()
                        finally:
                            worker.close()
                    finally:
                        live.close()
                else:
                    live.close()
