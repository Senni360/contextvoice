# T3 live context and hotkey dictation

T3 context is opt-in. In serve and standalone desktop, --follow-t3 starts ONE
background refresher before recording; --t3-thread THREAD_ID pins selection and
implies follow mode. Audio consumes a detached prepared copy, never synchronously
captures the T3 DB. The collector reads private copies, never connects to, locks,
or writes the installed T3 app/source database.

Cold preparation can take tens of seconds or fail on the observed 2 GB source.
Wait for /health to report context_metadata.prepared: true. Standalone desktop
refuses recording while context is missing/stale; press again after preparation.
Server audio returns actionable **503 before ASR** without fresh context. A valid
copy remains usable during stalled/failed refresh, with explicit age/status.
Expired copies are never served.

Automatic selection is **recent-thread inference**, not the thread visible in
the UI. Other agents can update threads while you dictate. Use an exact ID for
predictable binding and focus the intended composer yourself. Pinning neither
navigates T3 nor verifies UI focus.

## Run

From the integrated checkout in PowerShell:

~~~powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice\src'
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'

# Background preparation starts immediately; ASR loads on first clip by default.
& $python -m contextvoice.cli serve --t3-thread THREAD_ID --t3-context-max-age 30 --t3-context-refresh-interval 5

# In another terminal: wait until context_metadata.prepared is true.
Invoke-RestMethod http://127.0.0.1:8765/health

# Focus the intended composer, hold Ctrl+Alt+Space, speak, release.
& $python -m contextvoice.cli desktop --server-url http://127.0.0.1:8765 --t3-thread THREAD_ID --paste

# Standalone: preparation starts before listening; retry hotkey until ready.
& $python -m contextvoice.cli desktop --t3-thread THREAD_ID --paste

# Convenience inference when the exact ID is unavailable:
& $python -m contextvoice.cli desktop --follow-t3 --paste

# Background ranking: none (default), lexical, or embedding (CPU, model on D:).
& $python -m contextvoice.cli serve --t3-thread THREAD_ID --context-ranking lexical --context-top-k 64

# Optional ASR startup priming on its model-owning worker:
& $python -m contextvoice.cli serve --t3-thread THREAD_ID --warm-model --warmup
~~~

Warmup probes ASR before accepting audio, skipping decoder/resolver calls. CUDA
residency reserves the shared GPU lock until shutdown; quit before another GPU
job needs it. Without warmup, retained ASR loads lazily.

Paste safeguards check original window/focused control, released modifiers,
cancellation, and clipboard ownership. Changed focus skips delivery. The client
pastes with Ctrl+V and never presses Enter. Switching T3 conversations inside
the same focused control cannot be detected by Windows handles: keep the
intended conversation open until delivery completes.

## HTTP context and freshness

POST /transcribe, POST /context/refresh, and GET /context/status accept follow_t3,
t3_thread, context_ranking, context_top_k, repo, repeated markdown, and chat.
Overrides never change the configured default. follow_t3=false opts out unless
an explicit thread is supplied. Every combination of thread, ranking, and
sources has its own prepared entry; an unprepared override returns 503 and
schedules preparation.

**Live POST /context/refresh returns 202 immediately**, with status metadata.
It schedules/coalesces work, without waiting for a DB copy or promising readiness.
Poll /context/status with the **same parameters** for overrides; /health describes
only the default. HTTP refresh_context=true also schedules refresh and consumes
an existing fresh copy if available. Audio never waits for capture. Cancelled/
disconnected requests do not spawn replacement jobs. Shutdown stops scheduling,
signals provider cancellation, drains preparation, then closes the model worker,
provider copies, CPU rankers, and optional session store. The bounded collector
follow-up supports a default 25-second snapshot deadline and cancellation before
its close lock.

Freshness defaults to 30 seconds, measured from snapshot completion; repository
preparation/ranking time counts against that age. --t3-context-max-age adjusts
the limit. --t3-context-refresh-interval defaults to 5 seconds between completed
attempts. Both must be finite positive numbers. There is one background job total,
eight LRU prepared/source keys, and at most eight retained providers keyed by
thread, shared across source/ranking variants. In-flight refreshes coalesce.
Evicted jobs cannot repopulate replacement entries. Provider eviction closes
private copies on the refresher, never on an HTTP request.

With no explicit repo, the snapshot's effective project/worktree is used.
Repository preparation runs through PipelineWorker, serialized on the ASR owner
thread before inference's GPU section. T3 capture and union CPU ranking run on
the refresher. Touched-file changes invalidate the bounded repo cache; chat-only
changes do not force a full scan. A slow repository preparation can still occupy
the model worker; this change removes **T3 capture and live CPU ranking** from
the release/request path.

Manual/none flows retain existing behavior, including synchronous manual
POST /context/refresh. File transcribe with --t3-thread deliberately takes a
**one-shot synchronous snapshot**, without a service cache; its --refresh-context
forces file/manual collection. Use the server for interactive dictation and
asynchronous live refresh.

Ranking uses the merged T3/repo/explicit-source bundle and prior sanitized
messages/touched files, never the current utterance or reference transcript.
--context-top-k defaults to 64; zero selects no terms when ranking is enabled.
Ranking none retains all terms. One delayed CPU ranking service per backend is
shared across selections; fallback is visible in metadata. First CPU model
loading may be slow; this integration does not download models. Remote desktop
requests preparation before listening; server 503 refuses audio if its selection
is unavailable.

Invalid thread/ranking arguments return 422. Unavailable/mismatched explicit IDs
never fall back to another thread. Collector exceptions are suppressed; failure
appears as refresh_status: unavailable.

Live context_metadata includes thread/project, selection, ui_active_verified:
false, revision, counts, requested/actual ranking, refresh_ms, and CPU/fallback
diagnostics. Prepared results also expose age_seconds, max_age_seconds, status,
prepared, preparing, refresh_status, and consume_ms. Serialized context terms/
snippets/summary are empty; transcript/candidate fields describe recognized output.
timings_ms.t3_context measures consumption; total adds only consumption, excluding
background refresh. One-shot file timing includes snapshot preparation.
Plain/annotated output carries X-ContextVoice-T3-Selection.

Health/status read metadata without touching T3 data or loading a model.
Existing bearer-token and loopback-origin safeguards apply to all context routes.

## Composer-supplied sessions

When contextvoice.app.context_session is integrated, the app installs POST
/context/session using ContextSessionStore: eight RAM sessions and fixed
60-second TTL. /health.context_sessions_available reports availability.
Register bounded selected-thread messages immediately before sending audio:

~~~powershell
$body = @{thread_id='THREAD_ID'; messages=@(@{role='user'; text='rename useState'})} | ConvertTo-Json -Depth 5
$session = Invoke-RestMethod http://127.0.0.1:8765/context/session -Method Post -ContentType application/json -Body $body
# Send WAV/FLAC bytes to /transcribe?context_session=<context_session_id>
~~~

The session is fetched before ASR and **takes priority over server follow/thread/
ranking defaults**. The audio path does not invoke a T3 snapshot. Metadata records
source: context_session, selection: composer_supplied, and ui_active_verified:
false; installed UI focus is not verified. This path uses chat and touched-file
filename terms only. project_path is metadata and does not trigger repository
scanning or server live ranking.

Combining sessions with explicit follow_t3, t3_thread, repo, markdown, chat,
context_ranking, context_top_k, or refresh_context=true is rejected with 422.
Empty IDs are 422; missing/expired/evicted IDs return immediate 503 without ASR or
fallback. JSON hides context inventory/snippets/summary; plain output carries
selection. Origin/token safeguards protect registration. A server explicitly
configured with --follow-t3 still maintains its separate background default;
use a default/manual server for a session-driven flow requiring no DB copies.

## Other options and validation

Cloud ASR (--asr gemini-audio or openai-transcribe) requires --allow-cloud,
permitting audio/live context to leave this machine. Cloud decoder/resolver/LLM
decision context also requires that opt-in. Default model remains local Ollama;
Gemini audio uses its adapter default unless a google/gemini-* model is chosen.
--decision none|heard-first|trained|llm|jev and --decision-model D:\path\artifact.json
pass through to the pipeline. Defaults remain none; LLM cloud decisions require
--allow-cloud. These do not change selection or paste safeguards.

Fake-provider tests cover startup, stalled-capture fast refusal, cached
transcription during stalled refresh, expiry, thread/source isolation, coalescing/
LRU/provider bounds, detached copies, cancellation/cleanup, model-owner repo
preparation, CPU ranking reuse, manual opt-out, privacy, session priority/expiry/
conflict rejection, and CLI/desktop wiring. They need no installed T3 data,
GPU/model inference, or cloud calls. Real microphone accuracy, installed focus/
paste, and live warm acoustic latency remain unmeasured.

Observed provider captures motivating this change: live first 75.18s busy failure,
next 12.53s success; copied-state cold 189.57s, warm 455ms. The bounded collector
follow-up measured live timeout at 25.094s and close at 487ms. These are collector
measurements, **not product end-to-end latency** results.
