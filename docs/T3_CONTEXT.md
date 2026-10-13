# T3 conversation context

`contextvoice.context.t3` collects recent user/assistant messages, the effective
project/worktree path, actual changed/checkpoint files and exact salient terms.
It runs locally without LLM calls, GPU work, network requests or repository scans.

```python
from contextvoice.context.t3 import T3ContextProvider, collect_t3_context

# Retain this instance in a background context-preparation service.
with T3ContextProvider(thread_id=None, snapshot_timeout=25.0) as provider:
    snapshot = provider.snapshot()
    bundle = snapshot.context
    # Safe status output: counts/selection/revision/timings, not message bodies.
    print(snapshot.selection, snapshot.revision, snapshot.timings)

# Pin the composer thread when its ID is known; no silent fallback on a miss.
bundle = collect_t3_context(thread_id="your-thread-id")
```

`root` accepts the T3 home (default `~/.t3`), its `userdata` directory or a direct
SQLite filename. `statev2.sqlite` is preferred; legacy `state.sqlite` is used when
v2 is absent (or when explicitly supplied as `root`). A busy/current v2 store or a
missing/deleted v2 ID never falls through into older legacy state.
Import directly from `contextvoice.context.t3`; no package-level export is required.

## Selection and app integration

`T3ThreadSnapshot` exposes `thread_id`, `project_path`, `worktree_path`,
`workspace_root`, `title`, `updated_at`, `messages`, `touched_files`, `context`,
`selection`, `is_active`, `warnings`, `revision`, `cache_hit`, `cache_status` and
`timings`. `messages` is a chronological list of frozen `T3Message` objects with
`.role`, `.text`, `.created_at`, `.message_id`. `project_path` uses the worktree
when present; otherwise it uses the project's workspace root.

- `explicit_thread`: caller-supplied ID, including a child thread if explicitly
  requested. Missing/deleted IDs yield `unavailable`, never another conversation.
- `inferred_recent`: excludes deleted/archived/delegated/child threads, prefers
  unsettled top-level threads, ranks recent user messages/recorded visits and uses
  update time only when user/visit activity is absent. If all eligible threads are
  settled, it follows the most recent one.
- `unavailable`: empty context with short warning codes for missing, busy, corrupt,
  unsupported or resource-exhausted local state. Failed refreshes never silently
  serve a previously cached conversation.

**Neither default selection nor an explicit ID proves UI focus.** `is_active` is
`None`; inferred selection carries `ui_active_thread_unknown`. The observed client
settings do not persist a selected composer ID. Documented MCP `t3_thread_list`
reports the *calling* thread and `t3_thread_read` reads an explicit thread's state;
these are not evidence of the user's active composer. UI/MCP app integrations
should supply the exact selected ID when they can observe it.

`revision` (also `.version`) hashes bounded sanitized content, paths, selection
and terms. It stays stable across unchanged polls. `cache_hit` means the unchanged
**base database copy** was reused; the WAL and context are still refreshed.
`cache_status` is `database_copy`, `wal_refresh` or `unavailable`. `timings` contains
measured `copy_ms`, `read_ms`, `total_ms`. Retain the provider across requests and
prepare snapshots before recording/release; one-shot collection repeats cold
copying. Call `close()` on shutdown to remove private copies.

## Bounded background preparation and shutdown

`T3ContextProvider(..., snapshot_timeout=25.0)` applies one global time budget
in seconds to each `snapshot()` call, including lock wait, copying, every retry,
queries, extraction and revision generation. The value must be finite and
positive; booleans are rejected. `None` explicitly allows unlimited preparation.
The 25-second default accommodates the observed roughly 12-second SSD copy of a
2 GB store while limiting repeated checkpoint churn. It is a preparation budget,
not the dictation latency target.

`snapshot(*, cancel_event: threading.Event | None = None)` accepts a caller-owned
event. Setting it cancels queued or running preparation; a pre-set event stops
before source work. Use a fresh event (or clear it after the old call has drained)
for a later preparation on the same open provider.

`close()` signals permanent provider cancellation **before acquiring its lock**,
drains active preparation and deletes private copies. It is idempotent. Calls
after close return `snapshot_cancelled`; construct a new provider to restart.
Context-manager exit calls `close()`.

Timeout and cancellation return empty, `unavailable` snapshots with exactly
`warnings=['snapshot_timeout']` or `warnings=['snapshot_cancelled']`, empty
revision, `cache_hit=False`, and `cache_status='unavailable'`. No error text,
message payload or previously collected context is returned. Existing measured
copy/read/total timings remain available. The application owns any stale-context
age policy and should keep one background refresher rather than prepare snapshots
on recording/release.

Cancellation/deadline checks run before and after every at-most-1 MiB copy chunk,
between stages/retries, during bounded extraction, and through a SQLite progress
handler every 1,000 virtual-machine instructions. Lock waits check at most every
50 ms. These checks are cooperative: one blocking OS filesystem call or native
SQLite JSON operation cannot be forcibly interrupted and drains at the next
check. No source OS locks are introduced. A stopped recopy invalidates base-copy
reuse so a partial copy cannot be treated as a validated snapshot.

## Read-only capture and limits

SQLite connects **only to a private copy** under
`CONTEXTVOICE_DATA/runs/s2-t3/snapshots` (default D:). Source DB/WAL are copied with
ordinary binary file reads; no SQLite backup connection, original DB connection,
source `-shm` copy, auth-table query, migration or write occurs. Writes inside T3
state are rejected. Base-file metadata and WAL headers/salts are checked around
copying; safe WAL appends are accepted, while checkpoint/reset races allow up to
three attempts within the global budget before returning `snapshot_busy` (or
`snapshot_timeout` when the budget expires). A changed base DB requires a full recopy.
Copies contain sensitive local state: keep them private and close the provider.

Defaults: 20 messages, 4,000 characters per message, 24,000 total message
characters, 64 touched files, 256 terms, eight 500-character context snippets.
Messages are read from projection message tables; tool output, reasoning,
attachments and arbitrary provider/auth payloads are excluded. Common credential
assignments, prefixed environment credentials, auth/cookie headers, private keys,
known token formats and URL credentials are redacted before extraction. Sensitive
file paths (including `.env`) are excluded. Arbitrary unlabeled secrets cannot be
identified reliably; do not log/serialize full snapshots. Message/context/title
bodies are excluded from default dataclass representations.

Only file-change/checkpoint metadata counts as `touched_files`; mention alone is
not a write. Files are not opened. Very long messages are clipped, candidate thread
metadata is bounded to 256 eligible recent rows. Thread queries select bounded
JSON metadata fields rather than fetching and decoding entire payloads in Python;
message text extraction remains bounded to 64K before sanitization. Schema changes may make state
unavailable. This provider alone does not establish dictation accuracy or latency
for the complete product.

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/context/test_t3.py -q `
  --basetemp D:\contextvoice-data\tmp\s2-t3-unique-run
```
