# Separate T3 Code composer mic (sprint 2)

This is an opt-in **local web development fork**, not an installed-app change.
The mic records only after a click, stops at 55 seconds, and inserts text into the
current composer for review. It never sends a message. Cancel discards the result;
changing threads, disabling the composer, or unmounting releases the microphone.

## Source and isolation

- Upstream: <https://github.com/pingdotgg/t3code>, MIT.
- Pinned base: `98a6246d07624432a6e6d0ab4fb87bede90a49a6` (2026-10-13).
- Clone: `D:\contextvoice-data\t3code-fork`, branch `contextvoice-sprint2`.
- Runtime/home/cache/temp: `D:\contextvoice-data\t3-mic-runtime`.
- Patch: [patches/t3-mic.patch](patches/t3-mic.patch). No dependencies or build output in the patch.
- Setup verified against upstream [development runbook](https://github.com/pingdotgg/t3code/blob/98a6246d07624432a6e6d0ab4fb87bede90a49a6/docs/operations/development.md)
  and [architecture](https://github.com/pingdotgg/t3code/blob/98a6246d07624432a6e6d0ab4fb87bede90a49a6/docs/internals/overview.md).

The launcher passes an explicit separate `--home-dir`, loopback bind, and port
offset 2000 (preferred backend 15773, web 7733; occupied ports can shift).
It never copies/migrates the installed database, invokes the installed app,
or reads the main `.env`. Keep normal per-instance pairing credentials private.

## Exact commands

From the assigned ContextVoice worktree:

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-t3-mic
.\scripts\t3_mic.ps1 -Action Setup
.\scripts\t3_mic.ps1 -Action Check
```

In a separate terminal, start the local-only ContextVoice server. The CLI has
no `--no-allow-cloud` flag; omitting `--allow-cloud` explicitly selects its false
default. This command selects no decoder/resolver/cloud engine. No secrets are needed.

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-t3-mic
$env:PYTHONPATH = "$PWD\src"
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice serve --host 127.0.0.1 --port 8765 --asr whisper --device cpu --phonetic none --decoder none --resolver none
```

CPU avoids reserving the shared training GPU. For a coordinated GPU window, use
`--device cuda --warm-model`; the existing pipeline owns its GPU lock. Warm inference
retains the model after first use, not before. Do not claim the latency target without measurement.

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

## Bridge boundary and integration

The browser posts same-origin `/contextvoice/transcribe?cloud=false`. MediaRecorder
WebM/Ogg/MP4 is decoded in the browser, downmixed/resampled with OfflineAudioContext,
and encoded as mono PCM16 16 kHz WAV. The opt-in Vite bridge verifies literal loopback
Host/client address and matching Origin, rejects cross-site requests, enforces 2 MiB,
and forwards only to `http://127.0.0.1:<CONTEXTVOICE_PORT>/transcribe`. No redirects,
browser-supplied target URL, or browser-supplied bearer token are forwarded.

Before **each** transcription it requires `/health` to report `local_only=true`
and `engines.allow_cloud=false`. It keeps an optional inherited
`CONTEXTVOICE_API_TOKEN` on the server, sends `cloud=false`, and omits Origin on the
validated native hop. ContextVoice's existing same-origin policy is unchanged.
Health times out after 5 seconds; transcription after 120 seconds. Cancel aborts
the HTTP request but cannot guarantee interruption of model work already begun.

The mic appears only with `CONTEXTVOICE_MIC=1`, Vite development mode, a loopback
page, and the primary local environment. It is absent from production builds,
remote/relay pages, native mobile, pending approvals/questions, and disabled composers.
There is no new keyboard binding, settings surface, MCP method, or provider adapter.

The current fork passes `gitCwd` as repository context. **Active T3 conversation
collection is the core collector/app worker's integration**, not implemented here.
The existing API's `chat` parameter is a filesystem export path, not inline thread
text; this patch deliberately does not pretend that passing a thread ID supplies chat.

## Verification

- Browser WAV encoder output read by the shared Python `soundfile`: 16,000 samples,
  one channel, 16 kHz, 1.000 seconds, peak 0.25 (synthetic 440 Hz tone).
- Focused bridge/audio tests, web typecheck, lint, build, and integrated browser
  verification: pending at first source increment; updated after checks below.
- Real microphone hardware, human speech accuracy, model inference latency, and
  end-to-end live-conversation TermAcc/TermFA: **not measured**.

No shared Python dependency or shared-file changes are required. Fork dependencies
come from the upstream frozen lockfile; the web/server subset is installed under D:.
