# Web console hardening

Worker: `w/web-hardening`. Scope: `web/`, `tests/web/`, this document.
Addresses the three independent findings on `w/review-web-console`
(`cdf879f`, `docs/REVIEW_WEB_CONSOLE.md`). Review-owned files were read only;
their worktree remained clean after verification.

## Changes

- `web/audio.mjs`: install removable audio-track end listeners before awaiting
  worklet loading. An unexpected end immediately releases the stream/context and
  reports that recording was discarded. Validate live audio tracks before loading,
  after loading, and after context resume, covering ended tracks with no dispatched
  event as well. Startup rejects instead of entering recording. Explicit cancellation
  remains `AbortError`; detached listeners cannot affect a newer capture.
- `web/console.mjs`: apply the existing copy generation and disposal guard to
  rejected clipboard writes, preserving newer cancellation feedback and focus.
  A current copy failure still offers manual recovery and focuses the transcript.
- `web/console.css`: use existing `--muted` for the repository placeholder with
  opacity 1. The incumbent palette and layout are preserved.
- `tests/web/hardening.test.mjs`: seven offline Node regressions for module/resume
  track termination with and without events, already-ended/missing audio input,
  immediate resource release, and cancellation/listener ownership.
- `tests/web/browser-checks.mjs`: `runHardeningDOMChecks()` exercises current,
  stale-format, cleared-transcript, cancelled-request and disposed-page fake copy
  promises, plus computed placeholder contrast. No OS clipboard access.

No new dependencies or shared-file changes. Same-origin assets, response CSP,
explicit Record/Transcribe/Copy actions, and the 60-second ceiling are preserved.

## Verification (2026-10-12, Helium via T3 preview)

- **24/24 owner Node tests**; scoped `pytest tests/web -q`: **1 passed** (runs the
  Node suites). `git diff --check` passed.
- **11/11 independent Node assertions**, including the track-end assertion executed
  with its TODO option removed in a temporary copy under `tests/web/`. Together with
  owner suites: **35 passed, 0 failed, 0 skipped, 0 TODO**. Temporary copy removed;
  the original independent file was never edited.
- Owner browser suites: **26 DOM + 10 hardening DOM + 5 synthetic mic checks**.
  The five fake writes came only from five explicit simulated Copy clicks.
- Independent browser suites against the actual ASGI bridge and worker with an
  injected synthetic pipeline: **27 DOM + 10 synthetic mic + 5 audio checks**,
  zero failed checks. The readonly review fixture imports production code/assets
  from this worker's `src/` via `PYTHONPATH`.
- Independent startup reproduction: track `ended`, audio state `NO AUDIO`, Stop
  hidden, capture context `closed`, meter **0**, defect `reproduced: false`.
  Across permission/loading/resume/cancel/stop/pagehide races, **13/13 capture
  contexts closed and 13/13 synthetic streams ended**. Owner mic suite additionally
  closed **3/3** contexts and ended **3/3** streams.
- Independent delayed-copy reproduction: expected and actual cancellation notices
  match; focus remains `record`; transcript stays hidden; `reproduced: false`.
- Computed placeholder foreground **rgb(96,100,89)** on **rgb(251,250,246)**:
  **5.803711826:1**, above **4.5:1** (review measured previous color at 4.449:1).
- Full-length browser resample/decode: **60 seconds**, **960,000 mono 16 kHz frames**,
  **1,920,044 PCM16 WAV bytes**, estimated tone **440.028 Hz**. One extra source
  frame rejects before resampling. Shortened worklet cap produced exactly
  **19,200 frames at 96 kHz for 0.2 seconds**.
- After rebasing onto main `c4de022`, the scoped pytest check, all **35** Node
  assertions, and all **42** independent browser checks passed again with a
  freshly started fixture server. Browser console review found only expected
  resource errors from the deliberately injected HTTP failures; no uncaught JS
  exception was observed.

## Reproduction

From this worktree in PowerShell:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/web -q
node --test tests/web/audio.test.mjs tests/web/protocol.test.mjs tests/web/hardening.test.mjs
```

To execute the independent TODO as a real assertion without changing its file:

```powershell
$source = Get-Content -Raw C:/Users/senni/contextvoice-wt/review-web-console/tests/web_review/boundaries.test.mjs
$source = $source.Replace(", { todo: 'P1: ended listener is installed after addModule; see REVIEW_WEB_CONSOLE.md' }", '')
Set-Content -LiteralPath tests/web/independent-boundaries.tmp.test.mjs -Value $source
try { node --test tests/web/independent-boundaries.tmp.test.mjs }
finally { Remove-Item -LiteralPath tests/web/independent-boundaries.tmp.test.mjs }
```

For owner browser checks, run
`D:/contextvoice-data/venv/Scripts/python.exe tests/web/serve_mock.py --port 8897`,
open its loopback `/console/` in T3 preview, and evaluate
`import('/checks.mjs').then(m => m.runDOMChecks())`, then
`import('/checks.mjs').then(m => m.runHardeningDOMChecks())`.
Reload before evaluating `runSyntheticMicChecks()`; the latter two dispatch
synthetic `pagehide` and intentionally dispose the page. Stop the fixture server
and close the owned browser tab afterwards.

For independent browser checks, load the readonly `tests/web_review/serve_review.py`
using `runpy.run_path` and run its `build_app()` with uvicorn on loopback, keeping
`PYTHONPATH` pointed at this worktree. Evaluate the exported `runDOMReview()`,
`runMicrophoneReview()` and `runAudioReview()` from `/__review/checks.mjs`.
Reload after the microphone suite's synthetic pagehide.

## Limits

Spend **$0**. No model, GPU workload, cloud request, install, human microphone,
real clipboard read/write, paste, or external service was used. Browser microphones
were oscillator-backed MediaStreams; clipboard writes were deferred fake promises.
Real hardware disconnect/permission behavior and OS clipboard behavior remain
unmeasured. The Impeccable mechanical detector reports one pre-existing decorative
`border-left:4px` warning in `console.css`; it is outside these scoped fixes and
was preserved with the requested UI styling.
