"""Text-only Windows clipboard transactions; no native APIs loaded at import."""

from __future__ import annotations

import ctypes
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any


class ClipboardUnavailable(RuntimeError):
    """The clipboard cannot be safely replaced and restored."""


@dataclass(frozen=True)
class ClipboardChange:
    previous: str | None  # None means the clipboard was empty, rather than empty text.
    text: str
    sequence: int | None


class WindowsClipboard:
    """Keep snapshot/write and ownership-check/restore inside OpenClipboard.

    Rich or non-text formats are refused before mutation rather than flattened.
    A sequence check detects another writer, including one writing identical text.
    An injected API permits offline tests without accessing the real clipboard.
    """

    def __init__(self, api: Any = None) -> None:
        self.api = api

    @contextmanager
    def _open(self) -> Iterator[Any]:
        if self.api is None:
            self.api = _WindowsAPI()
        api = self.api
        window = api.create_window()
        if not window:
            raise ClipboardUnavailable("Clipboard owner window could not be created")
        try:
            if not api.open(window):
                raise ClipboardUnavailable("Clipboard is busy")
            try:
                yield api
            finally:
                api.close()
        finally:
            api.destroy_window(window)

    def replace(self, text: str, *, cancelled: Callable = lambda: False) -> ClipboardChange:
        with self._open() as api:
            # CF_TEXT, CF_OEMTEXT, CF_UNICODETEXT, CF_LOCALE are plain-text
            # formats (Windows can synthesize these). Any other format is rich.
            formats = api.formats()
            if formats - {1, 7, 13, 16}:
                raise ClipboardUnavailable("Clipboard contains unsupported non-text formats")
            previous = api.read_text() if formats else None
            if cancelled():
                raise ClipboardUnavailable("Clipboard delivery was cancelled")
            if not api.sequence():
                raise ClipboardUnavailable("Clipboard ownership cannot be tracked")
            try:
                api.write_text(text)
            except Exception:
                # Allocation is performed before EmptyClipboard. If a native
                # write fails after emptying, restore while we still own the lock.
                api.write_text(previous)
                raise
            return ClipboardChange(previous, text, api.sequence())

    def rollback(self, change: ClipboardChange) -> bool:
        with self._open() as api:
            if api.sequence() != change.sequence:
                return False
            api.write_text(change.previous)
            return True

    def owns(self, change: ClipboardChange) -> bool:
        if self.api is None:
            return False
        return self.api.sequence() == change.sequence


class HookClipboard:
    """Trusted injected copy/read hooks; native delivery uses WindowsClipboard.

    A custom backend should supply an atomic restore(change) hook to protect
    against writes between ownership checking and restoration. A copy hook may
    return its own sequence token; otherwise sequence() is sampled after copy.
    Copy-only hooks preserve legacy successful-delivery tests without OS reads.
    """

    def __init__(
        self,
        copy: Callable,
        read: Callable | None = None,
        sequence: Callable | None = None,
        restore: Callable | None = None,
    ) -> None:
        self.copy, self.read, self.sequence, self.restore = copy, read, sequence, restore

    def replace(self, text: str, *, cancelled: Callable = lambda: False) -> ClipboardChange:
        previous = self.read() if self.read else None
        if self.read and not isinstance(previous, str):
            raise ClipboardUnavailable("Injected clipboard snapshot is not text")
        if cancelled():
            raise ClipboardUnavailable("Clipboard delivery was cancelled")
        token = self.copy(text)
        if self.sequence and token is None:
            token = self.sequence()
        return ClipboardChange(previous, text, token if self.sequence else None)

    def owns(self, change: ClipboardChange) -> bool:
        if self.sequence and self.sequence() != change.sequence:
            return False
        return self.read() == change.text if self.read else True

    def rollback(self, change: ClipboardChange) -> bool:
        if self.restore:
            return self.restore(change)
        if self.read and self.owns(change):
            self.copy(change.previous)
            return True
        return False


class _WindowsAPI:
    """Small ctypes boundary; all handles and allocations have bounded lifetimes."""

    def __init__(self) -> None:
        from ctypes import wintypes as w

        self.user = ctypes.WinDLL("user32", use_last_error=True)
        self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        signatures = (
            (
                self.user,
                "CreateWindowExW",
                [
                    w.DWORD,
                    w.LPCWSTR,
                    w.LPCWSTR,
                    w.DWORD,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    w.HWND,
                    w.HMENU,
                    w.HINSTANCE,
                    w.LPVOID,
                ],
                w.HWND,
            ),
            (self.user, "DestroyWindow", [w.HWND], w.BOOL),
            (self.user, "OpenClipboard", [w.HWND], w.BOOL),
            (self.user, "CloseClipboard", [], w.BOOL),
            (self.user, "EmptyClipboard", [], w.BOOL),
            (self.user, "EnumClipboardFormats", [w.UINT], w.UINT),
            (self.user, "GetClipboardData", [w.UINT], w.HANDLE),
            (self.user, "SetClipboardData", [w.UINT, w.HANDLE], w.HANDLE),
            (self.user, "GetClipboardSequenceNumber", [], w.DWORD),
            (self.kernel, "GlobalAlloc", [w.UINT, ctypes.c_size_t], w.HGLOBAL),
            (self.kernel, "GlobalLock", [w.HGLOBAL], w.LPVOID),
            (self.kernel, "GlobalUnlock", [w.HGLOBAL], w.BOOL),
            (self.kernel, "GlobalFree", [w.HGLOBAL], w.HGLOBAL),
            (self.kernel, "GlobalSize", [w.HGLOBAL], ctypes.c_size_t),
        )
        for library, name, args, result in signatures:
            function = getattr(library, name)
            function.argtypes, function.restype = args, result

    def create_window(self):
        return self.user.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, None, None, None, None)

    def destroy_window(self, window):
        self.user.DestroyWindow(window)

    def open(self, window):
        return self.user.OpenClipboard(window)

    def close(self):
        self.user.CloseClipboard()

    def sequence(self):
        return self.user.GetClipboardSequenceNumber()

    def formats(self) -> set[int]:
        result = set()
        current = 0
        while True:
            ctypes.set_last_error(0)
            current = self.user.EnumClipboardFormats(current)
            if not current:
                if ctypes.get_last_error():
                    raise ClipboardUnavailable("Clipboard formats could not be read")
                return result
            result.add(current)

    def read_text(self) -> str:
        handle = self.user.GetClipboardData(13)
        if not handle:
            raise ClipboardUnavailable("Clipboard text could not be read")
        size = self.kernel.GlobalSize(handle)
        pointer = self.kernel.GlobalLock(handle)
        if not pointer:
            raise ClipboardUnavailable("Clipboard text could not be locked")
        try:
            if size < 2 or size % 2:
                raise ClipboardUnavailable("Invalid clipboard text")
            text = ctypes.string_at(pointer, size).decode("utf-16-le")
            if "\0" not in text:
                raise ClipboardUnavailable("Unterminated clipboard text")
            return text.split("\0", 1)[0]
        finally:
            self.kernel.GlobalUnlock(handle)

    def write_text(self, text: str | None) -> None:
        handle = None
        if text is not None:
            data = (text + "\0").encode("utf-16-le")
            handle = self.kernel.GlobalAlloc(0x0002, len(data))  # GMEM_MOVEABLE
            if not handle:
                raise ClipboardUnavailable("Clipboard text allocation failed")
        try:
            if handle:
                pointer = self.kernel.GlobalLock(handle)
                if not pointer:
                    raise ClipboardUnavailable("Clipboard text allocation could not be locked")
                try:
                    ctypes.memmove(pointer, data, len(data))
                finally:
                    self.kernel.GlobalUnlock(handle)
            if not self.user.EmptyClipboard():
                raise ClipboardUnavailable("Clipboard could not be emptied")
            if handle:
                if not self.user.SetClipboardData(13, handle):
                    raise ClipboardUnavailable("Clipboard text could not be written")
                handle = None  # Windows now owns the allocation.
        finally:
            if handle:
                self.kernel.GlobalFree(handle)
