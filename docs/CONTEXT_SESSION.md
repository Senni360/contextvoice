# Composer-supplied context sessions

The separate T3 development fork can send the selected thread's recent chat to
ContextVoice directly. This avoids copying or querying T3's installed database.
It supplies context for a specific recording; it does not verify the installed
app's focused composer. Selection is always `composer_supplied`, with
`ui_active_verified: false`.

## Interface

```python
from contextvoice.app.context_session import (
    ContextSessionStore,
    install_context_session_routes,
)

store = ContextSessionStore()  # max_sessions=8, ttl_seconds=60
install_context_session_routes(app, store)  # existing origin/token middleware applies
metadata = store.register({
    "thread_id": "selected-thread-id",
    "project_path": "D:/my-project",  # optional or null; metadata only
    "messages": [{"role": "user", "text": "rename useState in AuthProvider.tsx"}],
    "touched_files": ["src/AuthProvider.tsx"],  # optional
})
bundle, metadata = store.get(metadata["context_session_id"])
```

`register(payload) -> metadata` and `get(id) -> (ContextBundle, metadata)` are
synchronous and thread-safe. `get` returns detached copies for request-local
mutation. `close()` clears retained sessions at shutdown. The constructor allows
smaller capacities/TTLs and an injected monotonic `clock` for deterministic tests;
it rejects capacities above eight and TTLs above 60 seconds.

No repository collection callback runs here. The app worker may collect project
context separately on `PipelineWorker`, using the existing bounded collector.
The browser-supplied path is untrusted metadata, not an authorization to read
arbitrary files. Touched paths contribute filename terms and are never opened.

## HTTP contract

`POST /context/session`, `Content-Type: application/json`, accepts the same
payload. Messages run oldest to newest. Only `user` and `assistant` text enters
the collector; tool/system/reasoning/provider fields are ignored.

The response is **201**, with metadata directly at the top level:

```json
{
  "context_session_id": "opaque-random-id",
  "status": "ready",
  "thread_id": "selected-thread-id",
  "project_path": "D:/my-project",
  "selection": "composer_supplied",
  "ui_active_verified": false,
  "message_count": 1,
  "message_chars": 39,
  "touched_file_count": 1,
  "term_count": 3,
  "ttl_seconds": 60,
  "expires_in_seconds": 60,
  "refresh_ms": 0.5
}
```

Counts/timing above are illustrative. Response metadata never includes chat,
snippets, summary, touched-file inventory, or term inventory. It carries
`Cache-Control: no-store`. Payload validation raises `ValueError` directly;
HTTP responses use fixed messages: 400 malformed JSON/length, 415 content type,
413 oversized body, 422 invalid payload, 503 unavailable collector. Existing
server middleware supplies origin and bearer-token enforcement; the route adds
no CORS exception or alternative authentication path.

The app worker owns `/transcribe?context_session=ID` wiring. It must resolve
`store.get(ID)` before invoking ASR, and must use the existing private live-context
response format so bundle contents are not echoed. Missing, expired, evicted,
or invalid IDs raise `ComponentUnavailable`, with no fallback to default/live
context or another thread. Callers should register fresh context per recording.
Repository collection/ranking and session/query conflict handling belong to the
app integration, not this module.

## Bounds and lifetime

- At most eight sessions; oldest registrations are evicted first.
- Absolute 60-second TTL from registration completion; reads do not renew it.
  Expired entries are purged on the next operation, or all are released by `close`.
- Latest 20 supplied messages; at most 4,000 sanitized characters each and
  24,000 total. Newest messages get the character budget first. Individual raw
  text above 64,000 characters is rejected before sanitization.
- At most 64 unique safe relative paths, scanning at most 256 supplied entries.
  Paths above 2,048 characters, filenames above 100 characters, traversal,
  absolute/UNC/URL paths, credentials, secret files, and collector-ignored
  directories are dropped.
- At most 256 terms, eight snippets of at most 500 characters, and a 256 KiB
  HTTP body limit enforced while streaming, including without Content-Length.

Credential filtering reuses `context/t3.py` sanitization before text truncation,
and the bounded context collector applies its existing extraction filters.
Sanitization is best effort, not a guarantee of detecting every unknown secret.
Only the sanitized bundle and selection/count metadata remain in RAM. This
module never creates a T3 provider, accesses/copies a database, persists payloads,
reads project content, downloads models, or calls an LLM/GPU.

## Validation

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-context-bridge
$env:PYTHONPATH = "$PWD\src"
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/app/test_context_session.py -q --basetemp D:\contextvoice-data\tmp\s2-context-bridge-check
```

Focused tests cover fixed TTL, eviction, thread isolation, detached reads,
credential/file filtering, prohibited DB/copy/content reads, bounds, streamed
body limits, response privacy, and inherited origin/token middleware. These are
CPU-only tests with fake pipeline engines. Human microphone accuracy, acoustic
latency, installed-app focus, and the separate fork's actual request flow are
not measured by this module's tests.
