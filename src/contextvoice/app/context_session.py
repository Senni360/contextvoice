"""Short-lived composer-supplied context. No T3 database or project reads."""

from __future__ import annotations

import copy
import json
import math
import re
import secrets
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from contextvoice.context.collector import (
    _IGNORE_DIRS,
    CollectOptions,
    _secret_path,
    collect,
    spoken_forms,
)
from contextvoice.context.t3 import _sanitize
from contextvoice.types import ContextBundle, Term

from .pipeline import ComponentUnavailable

__all__ = ["ContextSessionStore", "install_context_session_routes"]

_MAX_MESSAGES = 20
_MAX_MESSAGE_CHARS = 4000
_MAX_CHAT_CHARS = 24000
_MAX_FILES = 64
_MAX_TERMS = 256
_MISSING = "Context session unavailable or expired; register fresh context before transcription."


def _label(value: object, name: str, limit: int) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > limit
        or any(ord(c) < 32 or ord(c) == 127 or 0xD800 <= ord(c) <= 0xDFFF for c in value)
        or _sanitize(value) != value
        or "[redacted]" in value
    ):
        raise ValueError(f"{name} must be a bounded credential-free string")
    return value.strip()


def _messages(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list):
        raise ValueError("messages must be an array")  # noqa: TRY004 - public payload error contract
    result, remaining = [], _MAX_CHAT_CHARS
    # Payload order is oldest to newest. Newest messages get the character budget.
    for message in reversed(value[-_MAX_MESSAGES:]):
        if not isinstance(message, dict):
            raise ValueError("messages must contain role/text objects")  # noqa: TRY004
        if message.get("role") not in ("user", "assistant"):
            continue  # Never ingest tools, reasoning, provider state, or system messages.
        text = message.get("text")
        if (
            not isinstance(text, str)
            or len(text) > 64000
            or any(0xD800 <= ord(c) <= 0xDFFF for c in text)
        ):
            raise ValueError("message text must be a string of at most 64000 characters")
        # Redact before truncating so credentials crossing a retained boundary vanish.
        text = _sanitize(text)[: min(_MAX_MESSAGE_CHARS, remaining)]
        if text.strip():
            result.append({"role": message["role"], "text": text})
            remaining -= len(text)
        if not remaining:
            break
    return list(reversed(result))


def _files(value: object) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("touched_files must be an array")  # noqa: TRY004
    result: list[str] = []
    # Bound traversal too, even for direct non-HTTP callers.
    for path in value[: _MAX_FILES * 4]:
        if not isinstance(path, str) or not path or len(path) > 2048:
            continue
        if (
            _sanitize(path) != path
            or any(ord(c) < 32 or ord(c) == 127 for c in path)
            or ":" in path
            or "[redacted]" in path
        ):
            continue
        windows = PureWindowsPath(path)
        parsed = PurePosixPath(path.replace("\\", "/"))
        if (
            windows.drive
            or windows.root
            or parsed.is_absolute()
            or ".." in parsed.parts
            or any(_secret_path(Path(part)) for part in parsed.parts)
            or any(part.lower() in _IGNORE_DIRS for part in parsed.parts)
            or not re.fullmatch(r"[\w. @+()/\-]+", str(parsed))
            or not 1 <= len(parsed.name) <= 100
            or parsed.name in {".", ".."}
        ):
            continue
        normalized = str(parsed)
        if normalized not in result:
            result.append(normalized)
        if len(result) == _MAX_FILES:
            break
    return result


@dataclass(frozen=True)
class _Session:
    deadline: float
    bundle: ContextBundle = field(repr=False)
    metadata: dict[str, Any]


class ContextSessionStore:
    """Thread-safe bounded RAM store with absolute TTL and oldest-first eviction.

    Expiry is checked on every operation; access never renews a session. Expired
    entries are removed lazily. No payloads are persisted or logged.
    """

    def __init__(
        self,
        *,
        max_sessions: int = 8,
        ttl_seconds: float = 60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            isinstance(max_sessions, bool)
            or not isinstance(max_sessions, int)
            or not 1 <= max_sessions <= 8
        ):
            raise ValueError("max_sessions must be an integer between 1 and 8")
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(ttl_seconds)
            or not 0 < ttl_seconds <= 60
        ):
            raise ValueError("ttl_seconds must be finite, positive, and at most 60")
        self.max_sessions = max_sessions
        self.ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: OrderedDict[str, _Session] = OrderedDict()

    def _purge(self, now: float) -> None:
        for session_id, session in list(self._sessions.items()):
            if session.deadline <= now:
                del self._sessions[session_id]

    def register(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Sanitize and collect supplied chat/files; return only selection/counts."""
        started = time.perf_counter()
        if not isinstance(payload, dict):
            raise ValueError("context payload must be an object")  # noqa: TRY004
        thread_id = _label(payload.get("thread_id"), "thread_id", 512)
        project_path = payload.get("project_path")
        if project_path is not None:
            project_path = _label(project_path, "project_path", 2048)
        messages = _messages(payload.get("messages"))
        files = _files(payload.get("touched_files", []))
        bundle = collect(
            chat=messages,
            options=CollectOptions(
                max_terms=_MAX_TERMS,
                max_chat_messages=_MAX_MESSAGES,
                max_snippets=8,
                snippet_chars=500,
                max_total_bytes=262144,
            ),
        )
        terms = {term.text: term for term in bundle.terms}
        for path in files:
            name = PurePosixPath(path).name
            terms.setdefault(
                name, Term(name, spoken_forms(name), 1.8, "file", "composer:file_change")
            )
        bundle.terms = sorted(terms.values(), key=lambda term: (-term.weight, term.text))[
            :_MAX_TERMS
        ]
        metadata = {
            "status": "ready",
            "thread_id": thread_id,
            "project_path": project_path,
            "selection": "composer_supplied",
            "ui_active_verified": False,
            "message_count": len(messages),
            "message_chars": sum(len(message["text"]) for message in messages),
            "touched_file_count": len(files),
            "term_count": len(bundle.terms),
            "ttl_seconds": self.ttl_seconds,
            "expires_in_seconds": self.ttl_seconds,
            "refresh_ms": round((time.perf_counter() - started) * 1000, 3),
        }
        with self._lock:
            now = self._clock()
            self._purge(now)
            session_id = secrets.token_urlsafe(32)
            metadata["context_session_id"] = session_id
            self._sessions[session_id] = _Session(now + self.ttl_seconds, bundle, metadata)
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        return dict(metadata)

    def get(self, context_session_id: str) -> tuple[ContextBundle, dict[str, Any]]:
        """Fail closed for missing/expired IDs; return isolated data for this ID."""
        with self._lock:
            now = self._clock()
            self._purge(now)
            session = (
                self._sessions.get(context_session_id)
                if isinstance(context_session_id, str) and len(context_session_id) <= 128
                else None
            )
            if session is None:
                raise ComponentUnavailable(_MISSING)
            metadata = dict(session.metadata)
            metadata["expires_in_seconds"] = round(max(0, session.deadline - now), 3)
            return copy.deepcopy(session.bundle), metadata

    def close(self) -> None:
        """Release retained context, normally at server shutdown."""
        with self._lock:
            self._sessions.clear()


def install_context_session_routes(
    app: Any, store: ContextSessionStore, *, max_body_bytes: int = 262144
) -> None:
    """Install a bounded POST on the caller's origin/token-protected FastAPI app."""
    from fastapi import HTTPException, Request
    from starlette.concurrency import run_in_threadpool
    from starlette.responses import JSONResponse

    if (
        isinstance(max_body_bytes, bool)
        or not isinstance(max_body_bytes, int)
        or not 1 <= max_body_bytes <= 262144
    ):
        raise ValueError("max_body_bytes must be an integer between 1 and 262144")

    async def register_context(request):
        if (
            request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            != "application/json"
        ):
            raise HTTPException(415, "Send context with application/json Content-Type")
        try:
            length = int(request.headers.get("content-length", "0"))
        except ValueError:
            raise HTTPException(400, "Invalid Content-Length") from None
        if length < 0:
            raise HTTPException(400, "Invalid Content-Length")
        if length > max_body_bytes:
            raise HTTPException(413, "Context body exceeds the configured limit")
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > max_body_bytes:
                raise HTTPException(413, "Context body exceeds the configured limit")
            body.extend(chunk)
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            raise HTTPException(400, "Invalid context JSON") from None
        try:
            metadata = await run_in_threadpool(store.register, payload)
        except ValueError:
            raise HTTPException(
                422, "Invalid context payload; supply bounded thread/messages/files"
            ) from None
        except Exception:  # noqa: BLE001 - never echo collector errors or private text
            raise HTTPException(503, "Context registration unavailable") from None
        return JSONResponse(metadata, status_code=201, headers={"Cache-Control": "no-store"})

    # The optional dependency is imported locally; bind Request before FastAPI inspects it.
    register_context.__annotations__["request"] = Request
    app.add_api_route("/context/session", register_context, methods=["POST"])
