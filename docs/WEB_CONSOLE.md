# Local browser console

`web/` is a dependency-free browser companion. Serve it at **`/console/` on the
same loopback origin as the API**. Open `http://127.0.0.1:8765/console/` when the
lead's server integration is available. There is no build step, CDN, external
font, analytics, storage, service worker, model key, or automatic clipboard paste.

The visual direction is a practical recording workbench: warm paper, ink,
one green accent, Georgia headings, local sans/monospace faces, numbered stages,
and a ruled transcript surface. Native controls, visible focus, a skip link,
status announcements, responsive layout, and reduced-motion support are included.
All API text, errors, context metadata, and alternatives use `textContent`.

## Backend integration (owned by web-bridge / lead)

- Mount `StaticFiles(directory=<web assets>, html=True)` at `/console` so the
  canonical browser URL is `/console/` (relative asset URLs depend on the slash).
- Wheel packaging must include `web/` as `contextvoice/web`; the lead owns this.
- Permit browser fetches only on a strictly verified loopback same origin.
  Reject foreign and null origins and DNS rebinding. Keep bearer policy intact.
  The original middleware rejected *all* Origin headers, which blocks POSTs.
- Serve CSP `default-src 'self'; script-src 'self'; style-src 'self'; connect-src
  'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'` plus
  `X-Frame-Options: DENY` and `X-Content-Type-Options: nosniff` from the backend.
  The console has no inline scripts/styles and no external assets. Its HTML also
  supplies a restrictive meta CSP (frame restrictions require response headers).
- Token-enabled servers require an Authorization header even for the page.
  This alpha console does not provide secret entry or bypass authentication.
  If the page is reachable but an API call returns 401, it explains this limit.

Exact browser requests:

| Action | Request |
| --- | --- |
| Connection / options / busy / warm state | `GET /health` |
| Transcribe | `POST /transcribe?output=json&repo=<URL-encoded optional server path>` |
| Refresh project context | `POST /context/refresh?repo=<URL-encoded optional server path>` |

Transcription body is **raw mono 16 kHz PCM16 WAV bytes**, with
`Content-Type: audio/wav` and `Accept: application/json`. It is neither multipart
nor JSON/base64. Refresh has no body. Blank repository paths omit `repo`.
There are no engine overrides, resolver calls, model loading, or warm-up calls
in the UI; server options are read only. Health polling runs every 10 seconds
while visible, with a 6-second timeout; POSTs have a 120-second waiting timeout.

Current health contract: `status: "ok"`, `busy`, `local_only`, `engines`, and
optional `asr_residency: {enabled, state, session_active, device, gpu_exclusive}`.
Only successful validated health establishes connection. Unknown residency
stays unreported; configured device `auto` is not treated as an actual device.
Failed health removes stale policy/options/activity claims and disables sending.

Current backend limits are **60 seconds / 32 MiB**. The UI never exceeds 60
seconds. It honors lower `limits.max_duration_seconds` / `limits.max_audio_bytes`
if a future health response includes them (equivalent top-level fields accepted).
Without those fields it explicitly uses current defaults; custom lower backend
limits can still return 413/422. The byte limit also bounds encoded WAV duration.

## Audio and results

Uploads must be WAV or FLAC. Container metadata is checked before decoding:
duration, valid nonempty sample count, 1–8 channels, 8–192 kHz sample rate,
32 MiB input ceiling, and a 24-million decoded-sample memory ceiling.
Unknown-length FLAC and malformed/unsupported WAV are rejected clearly.
Browser FLAC decoding varies; an unsupported file prompts PCM WAV conversion.
Web Audio mixes channels equally and `OfflineAudioContext` resamples to 16 kHz.
PCM encoding clamps finite samples to signed little-endian 16-bit values.

Record explicitly requests microphone access, then uses a local AudioWorklet
to collect PCM with a visible elapsed timer and input-level meter. Its output
is silent. It has a sample-count ceiling as well as a wall-clock deadline.
Stop releases tracks and the live AudioContext before preparing a WAV;
Cancel discards the recording. Cancelling pending permission stops any late
stream immediately when permission resolves. Pagehide aborts pending requests,
stops tracks, closes live AudioContexts, and drops retained audio/result state.
OfflineAudioContext has no `close()`; bounded rendering completes locally,
disconnects its source, and cancellation prevents its result from being used.

Plain and annotated wording come from `PipelineResult.to_dict()`.
Rich span selectors change only the plain view, joining selected candidates
with spaces using the repository's `RichTranscript.plain()` rule. Resetting all
selectors to option zero restores the exact original `plain` string.
Annotated text always retains original server evidence. A Resolved view appears
only when `resolved` is a string. Scores are labeled heuristic evidence.
Warnings, context term count, stage statuses, and server timing are displayed
only when returned. Empty speech has nothing to copy. New audio or a new request
clears previous output, avoiding stale success claims.

Copy writes only when the user presses **Copy text**. If browser clipboard
access fails, the transcript remains selectable for manual copying.
Cancelling or timing out a POST stops browser waiting; native server processing
may continue. The UI states this and uses health to determine server readiness.

## Offline verification

Run from `C:/Users/senni/contextvoice-wt/web-console` in PowerShell:

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/web-console/src'
$env:PYTHONPYCACHEPREFIX='D:/contextvoice-data/runs/web-console/pycache'
$env:RUFF_CACHE_DIR='D:/contextvoice-data/runs/web-console/ruff-cache'
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/web -q -p no:cacheprovider
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check tests/web
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff format --check tests/web
node --test tests/web/audio.test.mjs tests/web/protocol.test.mjs
Get-ChildItem web/*.mjs,web/*.js,tests/web/*.mjs | ForEach-Object { node --check $_.FullName }
```

Standalone **mock API** preview (never starts the app or loads a model):

```powershell
& D:/contextvoice-data/venv/Scripts/python.exe tests/web/serve_mock.py --port 8877 --write-fixtures
```

Open `http://127.0.0.1:8877/console/` in the T3 collaborative preview.
The mock applies the same strict CSP, DENY and nosniff headers as the integration
brief. `--write-fixtures` optionally uses the existing `soundfile` dependency to
write a synthetic FLAC under D:; omit it for a standard-library-only mock server.
The `/fixture.wav` route always serves a generated one-second stereo 48 kHz tone.

For the real DOM/Web Audio checks, evaluate these promises in the mock page:

```javascript
await (await import('/checks.mjs')).runDOMChecks();
await (await import('/checks.mjs')).runSyntheticMicChecks();
```

The microphone check replaces `getUserMedia` with synthetic oscillator streams;
the DOM check replaces clipboard writes with a collector. Neither uses real
microphone input or the system clipboard. The microphone check dispatches
pagehide at the end to verify cleanup: reload the page before further review.
The fixture API supports only synthetic test data, explicit failure modes,
and bounded delays. Its model output/timing is a fixture, never measured ASR.

Measured on 2026-10-12:

- **17/17 Node tests passed**, including RIFF/PCM correctness, clipping,
  metadata limits, stereo downmix, worklet sample bounds/silent output, late
  permission cancellation, context cleanup, query/body/401/cancel contracts.
- Scoped pytest **1 passed** (runs those 17 Node tests); Ruff check and format
  check passed. All **7 JS files** passed `node --check`.
- **26/26 DOM checks passed** at 1280 px, 390 px and 320 px widths. Native
  keyboard radio switching and select ArrowDown/Enter worked with visible focus.
- **5/5 synthetic microphone checks passed**; all **3 capture AudioContexts
  closed** and all **3 capture streams ended** after Stop, Cancel and pagehide.
- Real OfflineAudioContext resampling: one-second 48 kHz tone became exactly
  **16,000 frames / 32,044 bytes**, mono 16 kHz PCM16. A 440 Hz input measured
  **440.51 Hz** by positive zero crossings in the middle 15,800 output samples.
  Both generated WAV and **34,119-byte stereo 48 kHz FLAC** uploads prepared
  successfully in the reviewed Helium browser.
- Contrast ratios against the panel surface: main text **13.82:1**, muted text
  **5.80:1**, green text **8.11:1**, input boundary **3.55:1**. No inline script
  or style nodes/attributes. Reduced-motion CSS disables animation/transitions.
- Console inspection found only expected HTTP 401/503 fixture error messages;
  no uncaught JS or CSP errors. No horizontal overflow at 320/390/1280 px.

Evidence: `D:/contextvoice-data/runs/web-console/browser-report.json`,
`desktop.png`, `mobile.png`, and `synthetic.flac` (all mock/synthetic artifacts).
Spend **$0**. No installs, model calls, GPU work, real dictation, or real clipboard
writes. No new dependencies: production is vanilla browser JS; tests use Node
built-ins and Python stdlib (optional FLAC fixture uses existing soundfile).

Live end-to-end ASR accuracy/latency and actual microphone hardware behavior are
**not measured**. Browser-specific FLAC support and custom unreported backend
limits remain practical constraints. Backend origin/auth/mount/packaging work
belongs to web-bridge and the lead; this branch makes no backend edits.
