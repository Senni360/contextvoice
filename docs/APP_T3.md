# T3 live context and hotkey dictation

T3 context is opt-in. `--follow-t3` refreshes a read-only snapshot before every
clip; `--t3-thread THREAD_ID` pins that snapshot to an exact thread and implies
follow mode. The collector reads copied T3 data, never writes the installed app
or its data. This app integration requires `contextvoice.context.t3` from the
collector branch, with `T3ContextProvider(root=None, thread_id=None).snapshot()`.

Automatic selection is **recent-thread inference**, not the thread currently
visible in the UI. Other agents can update other threads while you dictate.
For predictable context, use `--t3-thread` with the ID of the conversation you
intend to address, and focus that conversation's composer yourself. Pinning
context does not navigate T3 or verify its active composer.

## Run

From the integrated checkout in PowerShell, using the shared Python environment:

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice\src'
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'

# Local server, pinned context. Model loads on the first clip by default.
& $python -m contextvoice.cli serve --follow-t3 --t3-thread THREAD_ID

# In another terminal: focus the intended T3 composer, hold Ctrl+Alt+Space,
# speak, then release. Paste remains a separate opt-in.
& $python -m contextvoice.cli desktop --server-url http://127.0.0.1:8765 --t3-thread THREAD_ID --paste

# Standalone desktop, or one audio file:
& $python -m contextvoice.cli desktop --t3-thread THREAD_ID --paste
& $python -m contextvoice.cli transcribe D:\contextvoice-data\recordings\clip.wav --t3-thread THREAD_ID --output json

# Convenience inference when an explicit thread ID is unavailable:
& $python -m contextvoice.cli desktop --follow-t3 --paste

# Deliberate startup priming, once the latency warmup API is integrated:
& $python -m contextvoice.cli serve --t3-thread THREAD_ID --warm-model --warmup
```

`--warm-model --warmup` performs the ASR probe on the model-owning worker before
accepting audio. It skips decoder/resolver calls. CUDA residency reserves the
shared GPU lock until shutdown; quit the service before another GPU job needs
it. Without `--warmup`, retained mode keeps its existing lazy first-clip load.

The existing paste safeguards check the original window and focused control,
released modifiers, cancellation, and clipboard ownership. Changed focus skips
delivery. The client pastes with Ctrl+V; it never presses Enter. Switching T3
conversations inside the same focused control cannot be detected by those
Windows handles: keep the intended conversation open until delivery completes.

## HTTP context and privacy

`POST /transcribe` and `POST /context/refresh` accept `follow_t3=true` and
`t3_thread=THREAD_ID` query parameters. They can enable live context on a default
server; a request thread override affects only that request. `follow_t3=false`
opts out of server defaults unless an explicit request `t3_thread` is supplied.
Existing `repo`, repeated `markdown`, and `chat` arguments add explicit sources
to the snapshot; the collector owns automatic worktree and touched-file context.

Snapshots are collected afresh, independent of the ordinary context age limit.
An unavailable collector, missing thread, or mismatched explicit ID returns 503
before ASR; no older snapshot is silently reused. Collector exception payloads
are suppressed. Invalid thread IDs return 422.

Live JSON results include `context_metadata`: selected thread ID, project path,
selection (`explicit_thread` or `inferred_recent_thread`),
`ui_active_verified: false`, term/message/touched-file counts, and `refresh_ms`.
They replace the ordinary serialized context with an empty bundle, so live
conversation snippets/summary and the full term inventory are not echoed.
Transcript/rich candidate fields still describe recognized output. JSON timing
`t3_context` includes snapshot preparation; `total` adds that preparation to the
pipeline wall time. These fields are diagnostics, not a measured acoustic claim.
Plain/annotated HTTP output includes `X-ContextVoice-T3-Selection`.

`GET /health` exposes the server's configured selection and last default-mode
snapshot status without reading T3 data or loading a model. Per-request overrides
do not change that configured/default status. CLI/local desktop show selection
on stderr. API authentication and loopback-origin safeguards remain in force.

Cloud ASR (`--asr gemini-audio` or `--asr openai-transcribe`) requires
`--allow-cloud`, permitting audio and live context to leave this machine. The
same opt-in covers cloud decoder/resolver context. The default model flag remains
local Ollama; Gemini audio chooses its adapter default unless `--model
google/gemini-*` is explicitly supplied. No cloud calls are needed for live T3
integration tests.

## Validation scope

Focused fake-provider tests cover refresh after message/thread changes, explicit
binding, stale-context refusal, response privacy, source merging, CLI/HTTP/desktop
wiring, cloud ASR authorization, and worker-thread startup priming. Real microphone
accuracy, installed T3 focus/paste, and acoustic/warm GPU latency remain unmeasured.
