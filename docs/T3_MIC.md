# Separate T3 Code composer mic (sprint 2)

This is an opt-in **local web development fork**, not an installed-app change.
The mic records only after a click, stops at 55 seconds, and inserts text into the
current composer for review. It never sends a message. Cancel discards the result;
changing threads, disabling the composer, or unmounting releases the microphone.

## Source and isolation

- Upstream: <https://github.com/pingdotgg/t3code>, MIT.
- Pinned base: `98a6246d07624432a6e6d0ab4fb87bede90a49a6` (2026-10-13).
- Clone: `D:\contextvoice-data\t3code-fork`, branch `contextvoice-sprint2`.
- Fork commits: `21738963` (original mic), `06c1795a` (selected-conversation sessions).
- Runtime/home/cache/temp: `D:\contextvoice-data\t3-mic-runtime`.
- Patch: [patches/t3-mic.patch](patches/t3-mic.patch). No dependencies or build output in the patch.
- Setup verified against upstream [development runbook](https://github.com/pingdotgg/t3code/blob/98a6246d07624432a6e6d0ab4fb87bede90a49a6/docs/operations/development.md)
  and [architecture](https://github.com/pingdotgg/t3code/blob/98a6246d07624432a6e6d0ab4fb87bede90a49a6/docs/internals/overview.md).

The launcher passes an explicit separate `--home-dir`, loopback bind, and port
offset 2000 (preferred backend 15773, web 7733; occupied ports can shift).
It never copies/migrates the installed database, invokes the installed app,
or reads the main `.env`. Keep normal per-instance pairing credentials private.
It enables upstream's bundled-dev mode to avoid browser resource exhaustion from
thousands of parallel source imports. Initial dev startup can still take several minutes.

## Exact commands

From the assigned ContextVoice worktree:

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-t3-mic
.\scripts\t3_mic.ps1 -Action Setup
.\scripts\t3_mic.ps1 -Action Check
```

In a separate terminal, start the **integrated** local-only ContextVoice server,
including the context-session route and background-worker session handling. The CLI has
no `--no-allow-cloud` flag; omitting `--allow-cloud` explicitly selects its false
default. This command selects no decoder/resolver/cloud engine. If native API
authentication is configured, inherit its token into the launcher process through
`CONTEXTVOICE_API_TOKEN`; the browser never receives it.

```powershell
Set-Location C:\Users\senni\contextvoice
$env:PYTHONPATH = "$PWD\src"
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli serve --host 127.0.0.1 --port 8765 --asr whisper --device cpu --phonetic none --decoder none --resolver none
```

CPU avoids reserving the shared training GPU. For a coordinated GPU window, use
`--device cuda --warm-model --warmup`; the existing pipeline owns its GPU lock.
`--warmup` loads/tests ASR before accepting audio. Do not claim the latency target without measurement.

Then start the separate T3 instance:

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-t3-mic
.\scripts\t3_mic.ps1 -Action Dev -ContextVoicePort 8765
```

Open its private pairing URL from dev-runner output in Helium. Add a local project,
open a thread, click the mic, speak, click Stop, review/edit the inserted text, then
send yourself. Permission denial, server absence, and transcription errors produce
actionable toasts. Stop the instance with Ctrl+C. `-Action Setup -SkipInstall` only
clones/applies the patch; Node 24.13.1 and Corepack/pnpm 11.10.0 are required.
On a fresh home, finish upstream onboarding and choose **Do not import projects**
to keep the sandbox independent, then add a local project manually.

## Bridge boundary and integration

At recording start, ChatView supplies the selected thread/draft's allocated thread ID,
effective project/worktree path, recent timeline messages, and selected checkpoint files.
The snapshot keeps the latest 20 messages, at most 4,000 characters each and 24,000
total, plus 64 distinct safe relative touched paths. It uses neither recent-thread
inference nor the installed T3 database. Unsent composer text is not conversation history.

After **Stop**, the browser posts same-origin `/contextvoice/context/session` JSON
`{thread_id, project_path, messages:[{role,text}], touched_files}`. The Vite bridge forwards
the bounded schema to native `POST /context/session` and returns only
`{context_session_id}` from its direct 201 metadata response. Registration happens
immediately before audio upload because native sessions have a fixed 60-second TTL.
The browser then posts `/contextvoice/transcribe?cloud=false&context_session=ID`.
Missing/invalid registration fails dictation; it never falls back to repo-only context.
Cancel, thread/draft changes, and composer target changes discard pending registration
and transcription responses. An aborted registration may remain in native RAM until expiry.

MediaRecorder
WebM/Ogg/MP4 is decoded in the browser, downmixed/resampled with OfflineAudioContext,
and encoded as mono PCM16 16 kHz WAV. The opt-in Vite bridge verifies literal loopback
Host/client address and matching Origin, rejects cross-site requests, enforces 2 MiB,
and enforces 128 KiB for JSON. It forwards only to the fixed native loopback
`/context/session` and `/transcribe` routes. No redirects,
browser-supplied target URL, or browser-supplied bearer token are forwarded.

Before **each** registration and transcription it requires `/health` to report `local_only=true`
and `engines.allow_cloud=false`. It keeps an optional inherited
`CONTEXTVOICE_API_TOKEN` on the server, sends `cloud=false`, and omits Origin on the
validated native hop. ContextVoice's existing same-origin policy is unchanged.
Health times out after 5 seconds; transcription after 120 seconds. Cancel aborts
the HTTP request but cannot guarantee interruption of model work already begun.

The mic appears only with `CONTEXTVOICE_MIC=1`, Vite development mode, a loopback
page, and the primary local environment. It is absent from production builds,
remote/relay pages, native mobile, pending approvals/questions, and disabled composers.
There is no new keyboard binding, settings surface, MCP method, or provider adapter.

The native app worker resolves the session before ASR, collects repository identifiers
from its project-path metadata on the serialized model worker, and returns private
transcription output. That integration is owned by the app/context-session workers;
the mic fork sends the published session API, not a filesystem `chat` export.
Native metadata uses `selection=composer_supplied`, `ui_active_verified=false`:
the UI supplies the selection, without claiming independent OS focus verification.

## Earlier contract verification (before the real ASR demo)

- Browser WAV encoder output read by the shared Python `soundfile`: 16,000 samples,
  one channel, 16 kHz, 1.000 seconds, peak 0.25 (synthetic 440 Hz tone).
- `vp test run apps/web/src/lib/contextVoiceAudio.test.ts apps/web/vite/contextVoice.test.ts`:
  **9 passed**. Tests exercise WAV headers/clipping, audio forwarding, fixed target/query,
  server-only credentials, Origin/Host rejection, cloud-enabled health refusal, explicit
  `cloud=false`, and empty/oversized bodies. No model or network outside loopback.
- `vp run --filter @t3tools/web typecheck`: **passed**.
- Targeted `vp lint` across all seven changed files: **zero errors**; the existing large
  `ChatComposer.tsx` emits React warnings in unchanged code. New mic/audio/bridge files
  emit no warnings. Impeccable's mechanical detector reported no findings on the mic UI.
- `vp run --filter @t3tools/web build`: **passed**, 8,490 modules, **6m57s**, with upstream
  chunk-size warnings. Output stays in `D:\contextvoice-data\t3code-fork\apps\web\dist`.
  The mic is deliberately dev-only; this is not a production mic route or installer.
- Integrated T3 preview in the separate bundled-dev instance, with a **software-generated
  tone and synthetic HTTP transcript**, not a physical mic/ASR: actual MediaRecorder →
  browser WAV conversion → Vite bridge → composer insertion passed. `soundfile` read
  **155,520 samples / 9.72s / mono 16 kHz**, **311,084 bytes**, peak 0.2021. The received
  request carried `cloud=false` and the D: repo, with no browser Origin on the native hop.
- Cancel preserved composer text and stopped streams. Switching drafts during recording
  stopped the stream and discarded audio. Permission denial showed the recovery toast.
  Across those attempts the synthetic backend received **one** transcription upload.
  Final browser console: **zero errors**; desktop screenshot checked, no horizontal overflow.
  No Send action or agent turn was submitted. Owned browser and dev/mock servers were stopped.
- The first unbundled attempt hit `net::ERR_INSUFFICIENT_RESOURCES`; bundled dev solved it.
  The filtered install initially missed the lint-plugin and scripts workspaces; Setup now
  includes both. An unbundled dependency-optimizer warning for `@clerk/clerk-js` did not recur
  in the verified bundled instance.
- Exported patch checked with a separate D: Git index against the pinned upstream base;
  launcher reverse-check also passed. Windows CRLF exports are normalized under D: before apply.
- Selected-conversation followup (`06c1795a`): **16 focused tests passed**, including
  message/file bounds, context JSON schema/size limits, server-only credentials,
  origin/cloud refusal, and mandatory session IDs. Web typecheck passed; new mic,
  context and bridge files pass targeted lint with no warnings. Existing ChatView/
  ChatComposer React warnings remain in upstream code. Impeccable detector: no findings.
- Followup production build passed: **8,491 modules / 2m02s**, upstream chunk warnings.
- Followup browser check in the isolated D: runtime used **seeded synthetic UI history,
  a generated 440 Hz stream, and a synthetic session/transcription backend**. The actual
  selected ID, D: repo and two recent user/assistant messages reached registration;
  the WAV request carried its returned session ID and `cloud=false`, without native-hop
  Origin. Composer insertion preserved existing text. First WAV: **351,404 bytes,
  175,680 samples / 10.98s / mono 16 kHz**.
- Followup Cancel and switching drafts during recording stopped tracks without a new
  registration/upload. Switching during an 8-second registration delay prevented its
  audio upload; switching during an 8-second transcript delay discarded its result.
  Across five synthetic recording attempts: **3 registrations / 2 audio uploads**,
  all tracks ended, no Send/provider turn, no post-authentication console errors,
  and no horizontal overflow. Owned browser and dev/mock services were stopped.
  This verifies the frontend/session contract, not native ASR.
- Real microphone hardware, human speech accuracy, model inference latency, and
  end-to-end live-conversation TermAcc/TermFA: **not measured**.

No new dependencies. Native session routing/transcription handling is now integrated on main.
Fork dependencies come from the upstream frozen lockfile; web/server plus scripts/lint tooling
are installed under D:.

## Real ASR end-to-end demo — 2026-10-13, 18:52

**Completed with synthetic spoken audio and real ASR; physical human microphone capture
is unverified.** [Screenshot](results/t3-mic-real-asr.png) is a reviewed 1280×800 PNG,
284,198 bytes. Its green evidence label was added to the browser for the screenshot;
the composer text is the actual unedited recognition result.

The isolated fork was actually launched with the existing `-Action Dev` command above
(web 7733, backend 15773, separate D: home). Native ContextVoice used the current main
Python environment, with this local-only command:

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice\src'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli serve --host 127.0.0.1 --port 8765 --asr whisper --device cuda --warm-model --warmup --no-asr-hints --phonetic none --fusion contextvoice.fusion.code_suggestions:suggest --decision heard-first --decoder none --resolver none
```

CPU-only cached Kokoro (`af_bella`, speed 1.0) spoke **“Rename use state in Auth Provider.”**
Only `getUserMedia`'s audio stream was substituted, using WAV → AudioContext →
MediaStreamDestination. The unchanged mic then ran actual MediaRecorder → browser
mono PCM16 16 kHz WAV → same-origin Vite bridge → native context session/Whisper
large-v3-turbo CUDA → editable composer. No synthetic HTTP transcript or ASR mock was used.
Recognized/composer text: **“Rename you state an auth provider.”** Heard-first retained
the recognition; this run did not correctly recover `useState` or `AuthProvider`.

- Selected allocated draft ID: `cac93a58-35ba-4e99-a9f6-0b4dc7920ddb`; project
  `D:\contextvoice-data\t3code-fork`. Registration returned 201; audio returned 200
  with `X-ContextVoice-T3-Selection: composer_supplied`. Session was consumed before
  ASR, with `ui_active_verified=false`. **0 prior messages, files, and terms**:
  this proves selected-draft routing, not contextual correction or live-history accuracy.
  The optional seeded-prior-context second run was not performed.
- Real engine reported `whisper`, word timestamps/probabilities, ASR hints disabled,
  decision `heard-first`, no warnings. Warm ASR **565.3 ms**, pipeline **614.9 ms**,
  native HTTP **629.5 ms**, browser audio HTTP **851.9 ms**, registration **436.3 ms**,
  Stop/transcribing → idle/editable composer **1448.5 ms**. One warm sample only.
- Source: 24 kHz mono PCM16, 61,856 samples / 2.5773 s / 123,756 bytes;
  SHA-256 `30fb38f77360e8ea284114b6be3c61e504cc580270107799a73e200272927043`.
  Actual native upload: 16 kHz mono PCM16, 48,960 samples / 3.06 s / 97,964 bytes,
  peak 0.5872; SHA-256 `c11e24f98fbfe9d3884370f32749256f72ea3dd13f636c6b45c8aa7bbfc20fe5`.
- Browser console: **23 startup errors** (16 backend-not-ready 502s, 7 pre-pairing
  WebSocket authentication errors), **0 after authentication / during the real demo**.
  No horizontal overflow. Recording track ended. No Send/provider turn, remote/cloud
  transcription, new dependency, build repetition, or installed-state migration.
- Owned browser tabs and all three owned services stopped at **18:54:48**; GPU released.
  Fork source/launcher were unchanged, so prior Node tests/typecheck/build remain applicable.
  Only this documentation and screenshot changed. Spend: **$0**.

Audio, generated-speech recipe, real request/context/pipeline/browser evidence, and the
optional observer all remain under `D:\contextvoice-data\t3-mic-runtime\real-*` and
`t3_mic_observe.py`. The observer saved actual outputs without replacing recognition or
responses; `real-native.ps1` reproduces its observed server launch. Installed T3 data
was not copied or modified. Physical capture, real-human accuracy, populated-history
context correction, and latency distributions remain unmeasured.
