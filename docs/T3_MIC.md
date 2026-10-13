# Separate T3 Code composer mic (sprint 2)

This is an opt-in **local web development fork**, not an installed-app change.
The mic records only after a click, stops at 55 seconds, and inserts text into the
current composer for review. It never sends a message. Cancel discards the result;
changing threads, disabling the composer, or unmounting releases the microphone.

## Source and isolation

- Upstream: <https://github.com/pingdotgg/t3code>, MIT.
- Pinned base: `98a6246d07624432a6e6d0ab4fb87bede90a49a6` (2026-10-13).
- Clone: `D:\contextvoice-data\t3code-fork`, branch `contextvoice-sprint2`.
- Fork commits: `21738963` (original mic), `06c1795a` (selected-conversation sessions),
  `5c0f7d40` (local preset, native result review, separately scoped cloud opt-in),
  `5b2d9894` and `cb2d51e4` (actual resolver status and experimental label).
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

In a separate terminal, start the fork-specific **local mic preset**. This opts in to
Whisper context hints, code-shaped suggestions, experimental acoustic verification,
and a warm CUDA model. The main CLI's global defaults remain unchanged. Omitting
`--allow-cloud` retains its false default. If native API
authentication is configured, inherit its token into the launcher process through
`CONTEXTVOICE_API_TOKEN`; the browser never receives it.

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-t3-mic
.\scripts\t3_mic.ps1 -Action Server -ContextVoiceRepo 'C:\Users\senni\contextvoice' -ContextVoicePort 8765
```

The equivalent exact server command, once the acoustic integration is on main:

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice\src'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli serve --host 127.0.0.1 --port 8765 --asr whisper --device cuda --asr-hints --fusion code-suggestions --acoustic-verify --warm-model --warmup --phonetic none --decoder none --resolver none
```

Use the shared GPU only in an agreed window and stop the owned server afterward.
CPU is unsupported by the frozen acoustic verifier, so it is not the best local
mic preset. `--decision` cannot be combined with `--acoustic-verify`. Hints and
experimental corrections can introduce unspoken identifiers: review the result.
Cloud/generative/hybrid engines remain separate explicit options, not this fork's default.

Both Dev and the bridge check real `/health` settings. A listener with different
settings is rejected without stopping it; select a free port and pass that port
to both commands. Server reports when it finds an already running matching service
and leaves ownership with its original launcher. Dev can start before a server is
present for CPU-only UI preparation, but the mic remains gated by health.

Then start the separate T3 instance:

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-t3-mic
.\scripts\t3_mic.ps1 -Action Dev -ContextVoicePort 8765
```

Open its private pairing URL from dev-runner output in Helium. Add a local project,
open a thread, click the mic, speak, click Stop, review/edit the inserted text, then
leave the result unsent for the demonstration. For a physical microphone run, use
these same two commands, select an existing thread with prior project messages,
allow Helium microphone permission, speak, and Stop. No generated audio device is
needed for the physical run. Permission denial, server absence, and transcription errors produce
actionable toasts. Stop the instance with Ctrl+C. `-Action Setup -SkipInstall` only
clones/applies the patch; Node 24.13.1 and Corepack/pnpm 11.10.0 are required.
On a fresh home, finish upstream onboarding and choose **Do not import projects**
to keep the sandbox independent, then add a local project manually.

## Explicit optional cloud correction

Only after generative integration is on main, and only for the approved public
fixture project/thread/audio, restart both owned services with an explicit opt-in:

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-t3-mic
.\scripts\t3_mic.ps1 -Action Server -ContextVoiceRepo 'C:\Users\senni\contextvoice' -AllowCloudCorrection -ContextVoicePort 8765
```

In the fork terminal (replace the ID if creating a different approved fixture thread):

```powershell
.\scripts\t3_mic.ps1 -Action Dev -AllowCloudCorrection -ContextVoicePort 8765 -CloudProjectPath 'D:\contextvoice-data\t3-mic-runtime\independent-auth-repo' -CloudThreadId '9b4ff715-8b6a-4710-8db7-9d73b03e8508'
```

This selects `--resolver generative --model openai/gpt-6.1-sol --allow-cloud` while
retaining local Whisper/hints/code-suggestions/acoustic verification/warm-model.
The bridge requires those exact health settings, the explicitly approved project
and thread, and a fresh registered session before allowing `cloud=true` audio.
Other project/thread registrations and unregistered uploads are rejected.
The mic and result visibly say **Cloud correction enabled · approved fixture only**.
Audio is posted only to the native loopback server. Optional Sol generative
correction uploads recognized text and project/conversation context, not audio; do not
use private T3 benchmark history or a private project. The launcher's default is
still local-only, and a default bridge refuses a cloud-enabled server.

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
The browser then posts `/contextvoice/transcribe?output=json&cloud=false&context_session=ID`.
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
and `engines.allow_cloud=false`, plus the local mic preset (Whisper CUDA, hints,
code-suggestions, acoustic-verify, warm-model, no decoder/resolver/decision, and
available context sessions). It keeps an optional inherited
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

The composer receives exact native `result.text`, including `resolved` acoustic
corrections. A dismissible Last dictation region retains that returned text and
highlights actual ambiguous `rich.spans` and acoustic `decisions`, displaying the
heard wording, returned alternatives, and output choice. Abstained choices retain
heard text. Correct recognition without alternatives is not marked uncertain.
The region shows the acoustic stage status and warnings; it does not claim a
calibrated confidence or rewrite the transcript. Editing the composer does not
change the recorded evidence, and changing composer targets hides that result.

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
context correction, and latency distributions remain unmeasured in this earlier run.

## Corrected-context follow-up preparation

The updated fork has **37 focused tests passing**, including exact `result.text`
insertion, rich alternatives, acoustic suggestions/abstentions, selected-context
snapshots, mismatched local preset rejection, and explicit fixture-scoped cloud
registration/upload checks. Web typecheck passes. New mic/result/bridge files have
zero targeted lint warnings; the existing composer React warnings remain.
The updated patch applies against the pinned upstream base with a separate D: Git index.

The D: independent auth fixture is a real local repository with `src/AuthProvider.tsx`
using `useState`. Its isolated native fork thread has two prior user instructions
read directly from `tests/context/test_collect.py` and `docs/CONTEXT.md`, plus its
actual source as prior context. This is seeded repository-sample history, not a
copied human conversation or an empty draft. Thread ID:
`9b4ff715-8b6a-4710-8db7-9d73b03e8508`. Preparation started no provider turn and
loaded no GPU model. Web build passed: **8,493 modules / 1m32s**, with upstream
chunk warnings. The launcher accepted matching mocked health, rejected a mismatched
hint setting, and left the existing owner alive; that ownership check loaded no model.

## Populated-context real ASR preflight — 2026-10-13, 20:35–20:41

The prototype run used approved `s2-lead-acoustic` source, an actual selected native
fork thread with **3 prior messages / 5 terms**, and the same CPU-generated Kokoro
speech device as the earlier run. Physical human microphone capture remains unverified.
No recognition or HTTP result was mocked, and no transcript was manually repaired.

- Best local preset returned **`rename you State in AuthProvider.`**: **1/2 exact
  identifier terms**, acoustic status `unchanged`, no offered alternatives or decisions.
  Composer insertion was exact. ASR **551.8 ms**, total pipeline **839.5 ms**,
  browser Stop → editable composer **1008.0 ms**. This is an honest local failure.
- The separately authorized public-fixture Sol generative run returned
  **`rename useState in AuthProvider.`**: **2/2 exact identifier terms**. Native
  `plain` retained the heard text; `resolved`/`text` and composer held the correction.
  Resolver `ok`, **3377.8 ms**; total **4231.1 ms**; Stop → editable composer
  **4427.0 ms**. Acoustic `fallback:unsupported_local_edit_or_input` preserved the
  resolved result and displayed its warning. This process predates the new
  generative rewrite decisions, so `decisions=[]` and no uncertainty was fabricated.
  The reviewed [screenshot](results/t3-mic-corrected-context.png) shows the prior
  instructions/source, actual composer result, and experimental cloud label.

Both native WAV uploads were **43,200 samples / 16 kHz mono / 2.7 seconds**, peak
**0.5952**. Audio went only to loopback. The explicit Sol run uploaded recognized
text and this public sample context. Both recording tracks ended, neither run sent
a provider message, and the page had no horizontal overflow. All owned tabs and
services stopped at **20:41:50**, releasing the GPU before 20:45.
Full real JSON/audio/health/browser evidence remains on D: under `corrected-preview-*`
and `corrected-generative-*`. The earlier preview screenshot is retained on D:;
the repository screenshot now contains the fresh main result below.

## Final merged-main demo — 2026-10-13, 20:55–20:57

Native imports used **only `C:\Users\senni\contextvoice\src`**, main `b0e29c5`
(research integration `ae984e2`). The fresh process used the explicit public-fixture
Sol preset, including `--generative-mode full`; health confirmed Whisper CUDA,
hints, code-suggestions, acoustic verification, warm-model, generative resolver,
`openai/gpt-6.1-sol`, and `allow_cloud=true`. The default launcher still selects
the best local preset without cloud. The physical-microphone main commands above
are definitive; physical human capture itself remains unverified.

The same selected native thread again supplied **3 prior messages / 5 terms**.
Native `plain` was **`rename you State in AuthProvider.`**; native `text`/`resolved`
and the actual unedited composer were **`Rename useState in AuthProvider.`**
(**2/2 exact identifier terms**, one generated-speech utterance). The response
returned two actual experimental `generative_rewrite` decisions:
`rename → Rename` and `you State → useState`, each with `probability=null`.
The review highlighted both returned heard spans and showed the actual choices.
Confidence is unknown; no alternatives or certainty were fabricated.

Resolver status **`ok`**, **6570.3 ms**; ASR **669.4 ms**; fusion **1248.0 ms**;
total pipeline **8505.8 ms**; browser audio HTTP **8645.8 ms**; Stop → editable
composer **8816.5 ms**. Acoustic verification reported
`fallback:unsupported_local_edit_or_input` (**17.8 ms**) and preserved the resolved
text, with its warning visible. These are single warm-run observations, not a
latency distribution or physical-microphone benchmark.

The final [reviewed screenshot](results/t3-mic-corrected-context.png) is
**1280×800 / 295,350 bytes**. Actual native audio was **43,200 samples / mono
16 kHz / 2.7 seconds**, peak **0.5952**. Audio remained on loopback; only recognized
text and this public prior context went to the explicitly opted-in Sol adapter.
The recording track ended. There were **0 console errors during the final run**,
no horizontal overflow, no manual transcript edit, and **no Send/provider turn**.
All owned tabs/services stopped and ports 8765/7733/15773/8778 were free at
**20:57:35**, releasing the GPU before the revised 21:10 limit.
Full actual context/request/pipeline/browser/health/audio evidence is on D: under
`corrected-main-*`; the observer did not modify results or responses.
