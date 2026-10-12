# Independent web console review — 2026-10-12

## Lead closure integration — 2026-10-12 20:19 CEST (18:19 UTC)

**All three documented console findings are closed for their reproductions.**
At the lead's direction, `w/review-closure` merged tested owner fix `36a868b`,
retaining that commit as ancestry and its `web/` source byte-for-byte. No direct
production edit was made. Preserved review tip `cdf879f` is also an ancestor.

The original independent startup assertion passed before TODO removal; only
its TODO option was removed. Final combined Node run: **35 passed, zero
failures/skips/TODOs**, including all **11 independent assertions**. Scoped
independent pytest with `--runxfail`: **114 passed, 2 Windows symlink skips
in 4.41 s**. Ruff lint/format and `git diff --check` passed. Logs:
`D:/contextvoice-data/runs/review-closure/pytest-webfix-final.txt` and
`node-webfix-final.txt`. Main `e417f16` was synced before this final test run.

The placeholder and stale-copy closures adopt the owner evidence in
[WEB_HARDENING.md](WEB_HARDENING.md), verified against the identical merged
source: **83 browser checks**, **13/13 independent synthetic streams ended and
capture contexts closed**, placeholder contrast **5.803711826:1**, and the
independent stale-rejection reproduction reports `reproduced: false` with
unchanged cancellation notice/focus. These browser measurements are the
owner's, not a new browser run by this integration worker. The historical
16/20 score is not reassessed, and no newly built wheel is claimed.

Spend **$0**; no new browser, models/GPU/cloud, real mic, OS clipboard or
dependencies. The earlier partial checkpoint and original findings below
remain historical evidence.

## Earlier integration checkpoint — 2026-10-12 20:16 CEST (18:16 UTC)

**Partial closure: the three console findings below remain open.** Review tip
`cdf879f` and its preceding independent test commit are preserved as ancestors
on `w/review-closure`. Exact discovered scope is `tests/web_review`, rather
than `tests/web_console_review`; its files and test assertions are retained.

Independent Node rerun: **10 passed, 1 TODO, zero unmarked failures**. The TODO
still executes and reports **Missing expected rejection** for a microphone
track ending during `audioWorklet.addModule()`. It was deliberately retained.
Scoped independent pytest across decoder/security/console: **114 passed,
2 Windows symlink skips in 4.28 s**; scoped Ruff lint/format passed. Logs:
`D:/contextvoice-data/runs/review-closure/{pytest-final,node-final}.txt`.

Owner fix `8536fa6` exists on `w/web-hardening`, but is not an ancestor of
main `36d3e9f` or this closure branch at this timestamp. Lead action: merge the
owner fix into main, sync this branch, then rerun the intact Node assertion;
remove its TODO only after it passes. Verify placeholder contrast and stale
clipboard rejection against the integrated fix before closing those findings.
The historical score, browser and packaged-wheel measurements are unchanged.
No new browser, model/GPU/cloud, real mic or OS clipboard use, dependencies or
production edits in this integration; spend **$0**.

## Historical independent review (preserved)

Implementation integrity **passes**: the recording workbench expresses the incumbent
paper/ink/green Operate system, with native inputs, numbered task stages, local preparation,
read-only server options, reviewable alternatives, and explicit Copy. Keep that identity.
The bundled detector reported one warning, `side-tab`, at `web/console.css:660` for the
notice border. In context it distinguishes task feedback consistently; it is not a
verified functional defect and does not justify restyling.

**Result: 16/20, Good; three verified findings: two P1, one P2.** No P0 found under the
reviewed fixtures. Fix the microphone startup race and placeholder contrast before release;
fix the stale clipboard rejection when touching the copy handler. Passing fixture checks
do not erase those separately recorded defects.

| Dimension | Score | Evidence / limit |
| --- | --- | --- |
| Accessibility | 3/4 | Keyboard controls, labels, landmarks, status messages and focus work; placeholder contrast misses AA. Screen-reader output not measured. |
| Performance | 3/4 | 54,936 bytes of initial CSS/JS/icon source assets; no external assets; bounded audio and polling; live contexts released. No hardware performance profile. |
| Responsive design | 3/4 | 320/390/1280 CSS px: no document overflow or clipped task rows in normal text sizes. Small touch targets and synthetic text scaling need follow-up. |
| Theming | 3/4 | Coherent named palette and deliberate light paper surface. A few state/placeholder colors are literal values; dark mode is outside the pinned brief. |
| Implementation integrity | 4/4 | Product-specific task flow, inert server text, explicit sending/copying, honest native-cancellation language; detector warning verified in context. |

## Scope and provenance

Original independent brief: accessibility/keyboard/focus/status; 320/390/desktop layouts;
inert model text; recording permission/start/stop/cancel races and track/context cleanup;
local WAV encoding/resampling, sixty-second and file limits; bounded network failures
401/409/415/500/503, server busy and native inference cancellation; plain/annotated Copy
only after a user action. Synthetic media streams were explicitly authorized. Real user
microphone input, ASR/GPU/model calls, clipboard writes/pastes, installs and subagents
were excluded. Changes are confined to `tests/web_review/` and this report.

Read `docs/TEAM.md` and `docs/ARCHITECTURE.md`. Applied
`C:/Users/senni/.agents/skills/impeccable/SKILL.md` and its `reference/audit.md`.
Ran context setup once with `--target web/index.html`; it printed the missing-product
guidance and completed without the root's reported Windows assertion. Scoped auditing
needed no init/interview. Ran the mechanical detector once; no update/install performed.

Starting assets were `cb0da66` / `6df9f09`. Their owner's prior proof was 17 Node tests,
26 DOM checks, five synthetic microphone checks, three streams stopped/contexts closed,
440.51 Hz resampling, and no CSP errors. Those are prior results, not this review's counts.
Rebased after the UI merge `d1c2fc3` and wheel inclusion `4ab1adc`; assets match main.
The real `create_app()` supplies the mount, strict same-origin middleware, CSP, worker
gate and health/residency. A synthetic pipeline supplies only transcription content and
bounded native-thread delays. Injected HTTP failures are explicitly test middleware.

## Verified findings

### [P1] An ended microphone track can enter RECORDING during startup

- **Location:** `web/audio.mjs:180`, `:197`, `:203`; `web/console.mjs` recording startup.
- **Category:** Implementation integrity / lifecycle. No claimed WCAG violation.
- **Repro:** use a synthetic MediaStream; defer `audioWorklet.addModule()` completion;
  end its audio track and dispatch `ended` during that await; release the module gate.
  `runMicrophoneReview()` reproduces this without requesting hardware input.
- **Observed:** track `ended`, UI `RECORDING`, Stop visible, capture context `running`,
  input level `0`. The same observation reproduced from the unpacked production wheel.
  An already-disconnected input can appear to be recording until Stop/Cancel or the
  deadline. Cancel releases resources; this is not an observed persistent device leak.
- **Cause / recommendation:** ended listeners are registered after module loading.
  Register them before asynchronous initialization; verify at least one live audio track
  before connecting and after initialization; discard and return to usable controls if
  the track ended. Preserve cancellation ownership so an old attempt cannot affect a new one.
- **Regression:** `boundaries.test.mjs` contains an executable Node TODO that expects
  startup rejection. It currently fails that expectation (“Missing expected rejection”)
  while the TODO keeps the review-only suite runnable. Remove TODO after the owner fix.
- **Suggested command:** `$impeccable harden`.

### [P1] Repository placeholder contrast is 4.449:1

- **Location:** `web/console.css:65` (`#72766b`) over `--surface: #fbfaf6`.
- **Category:** Accessibility / theming. WCAG 2.2 SC 1.4.3, normal text threshold 4.5:1.
- **Repro:** inspect computed placeholder and input background; calculate WCAG relative
  luminance. The ratio is **4.44924347:1**, below 4.5 without rounding up.
- **Impact:** the example repository path is harder to read for users with low vision.
  A separate input label exists, so this is not a missing-label finding.
- **Recommendation:** use the existing muted color (measured 5.804:1), or an equivalent
  token with a margin above 4.5. Preserve the palette.
- **Suggested command:** `$impeccable colorize` for this one contrast correction.

### [P2] Stale clipboard failure replaces newer cancellation status

- **Location:** `web/console.mjs:374–384`, `copyText()` catch branch.
- **Category:** Implementation integrity / status feedback. No claimed WCAG violation.
- **Repro:** fake `navigator.clipboard.writeText` with a deferred rejecting promise;
  press Copy on a result; start another transcription and cancel it; reject the old Copy.
  `runDOMReview()` records the old/new notice strings and hidden transcript state.
- **Observed:** “Request cancelled … server may still be processing” is replaced by
  “Clipboard access failed. Focus the transcript …” although the transcript is hidden.
  This also reproduces in the packaged browser. No automatic or real clipboard write occurs.
- **Recommendation:** apply the existing `copyVersion` / `state.disposed` guard to the
  catch branch as well as success; focus only a current, visible transcript.
- **Suggested command:** `$impeccable harden`.

## Independent measurements and positive findings

- **Offline:** nine owned pytest cases passed; with the existing web wrapper, ten pytest
  cases passed. Independent Node suite: **10 passed + 1 known-defect TODO**, zero unmarked
  failures. The owner suite's **17 Node tests** also passed through its wrapper. Ruff check,
  Ruff format check and both owned JS syntax checks passed.
- **Real DOM:** **27/27** assertions passed against checkout ASGI and again against the
  unpacked wheel at 320 px. Verified all five HTTP failure modes and successful retries,
  stale-result removal, truthful failed-health fields, busy write disabling, inert model/
  warning/candidate markup, exact repository query transport, and explicit plain/annotated
  fake clipboard collection. Exactly three simulated Copy clicks made three fake writes.
  The stale-rejection finding is recorded separately from passing assertions.
- **Native cancellation:** browser abort leaves the actual worker gate busy while a
  delayed synthetic native job drains; concurrent POST returns **409**; late completion
  cannot publish output. Offline ASGI test cancels the request task twice and verifies
  the gate remains held until completion. This does not measure real model cancellation.
- **Microphone:** **10/10** lifecycle assertions passed in both checkout and wheel;
  **13/13 capture contexts closed**, **13/13 synthetic streams ended** per run. Covered
  overlapping permission attempts, cancel during module loading/resume, stop/resample
  cancellation followed by newer upload, unexpected track end after startup, double Stop,
  Cancel and pagehide. The startup-disconnection defect is recorded separately. Real
  AudioWorklet cap: **19,200 frames at 96 kHz for 0.2 s**. Missing-flush acknowledgment
  is bounded by the existing 1.5-second timeout and releases capture resources.
- **Audio:** **5/5** browser assertions passed in checkout and wheel. A real full-length
  48 kHz OfflineAudioContext render produces **960,000 mono 16 kHz PCM16 frames**, exactly
  **1,920,044 bytes / 60.0 s**. One extra source frame rejects before resampling. Re-decoding
  this WAV preserves 60.0 s and retains zero live contexts. 440 Hz measured **440.028 Hz**
  by positive zero crossings over the specified 15,599-sample window. Combined render,
  rejection probe and file decode: **254 ms checkout / 263.5 ms wheel**, one run each;
  these are browser-local synthetic timings, not ASR latency or a benchmark.
- **Accessibility:** native Tab/skip-link enters the upload control; radio ArrowRight
  selects Annotated; select ArrowDown/Enter changes the plain choice while keeping
  annotation. Focus-visible outline is **3 px green**. Labels, main/banner/footer/regions,
  live notices, aria-busy and keyboard-accessible transcript are present. Main/muted/green
  contrasts: **13.822 / 5.804 / 8.107:1**; control boundary **3.546:1**.
- **Responsive:** no document horizontal overflow at **320/390/1280**; task row clipping
  check also empty. Screenshots inspected. Several controls are below the preferred 44 px
  height: radios 30.5 px, Copy 30.5 px at mobile, Recheck 29.5 px, select 36 px, Record 43 px.
  This alone does not prove WCAG 2.5.8 failure; its minimum is 24 px and spacing exceptions
  apply. Preserve the design; larger hit areas are a small optional improvement.
- **Text scaling observation:** doubling computed text and line heights through CSSOM
  at 320 px produced a 380 px document and clipped stage headings. This is a synthetic
  text-only stress test, **not native zoom or a verified WCAG 1.4.4 failure**. Follow up
  with native text scaling before asserting support. Normal-size layout remains usable.
- **Motion:** only record pulse and button transitions animate; reduced-motion CSS makes
  these static while green recording state, elapsed text and status feedback remain.
- **Console:** expected fixture HTTP 401/409/415/500/503 resource errors, plus connection-
  refused health polls while switching the stopped checkout fixture to the wheel fixture;
  no observed uncaught JS or CSP violations. No third-party console resources loaded.

## Actual wheel / local mount proof

Existing lead-built wheel:
`D:/contextvoice-data/runs/release-audit/final-1/wheel/contextvoice-0.1.0-py3-none-any.whl`.
SHA-256: `50b813d63cc155af4fbbf5cc395556b91cca7a9c44a336da294a248351a6af8d`.
All seven `contextvoice/web` files match the checkout bytes. The subprocess imports
`contextvoice.app.server` only from a hash-named unpacked wheel directory on D: and asserts
`_console_directory()` resolves its packaged fallback, with no checkout asset fallback.
**12/12 checks passed:** all seven assets and their CSP/DENY/nosniff, trailing-slash
redirect, `/docs` and `/redoc` 404 with `/openapi.json` 200, model-free health/residency,
same-origin PCM transcription through the packaged synthetic pipeline, and unchanged
token requirement. The shared venv has no hatchling/build; reused the existing wheel,
without installing or rebuilding. Packaged browser checks use port 8894 and that same
unpacked module tree. Normal review imports use the assigned worktree's `src`.

## Reproduction commands and evidence

From `C:/Users/senni/contextvoice-wt/review-web-console`:

```powershell
$env:PYTHONPATH="$PWD/src"
$env:PYTHONPYCACHEPREFIX='D:/contextvoice-data/runs/review-web-console/pycache'
$env:RUFF_CACHE_DIR='D:/contextvoice-data/runs/review-web-console/ruff-cache'
$env:TEMP='D:/contextvoice-data/runs/review-web-console'
$env:TMP=$env:TEMP
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/web_review tests/web -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/review-web-console/pytest-temp
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check tests/web_review
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff format --check tests/web_review
node --test tests/web_review/boundaries.test.mjs
& D:/contextvoice-data/venv/Scripts/python.exe tests/web_review/verify_wheel.py --wheel D:/contextvoice-data/runs/release-audit/final-1/wheel/contextvoice-0.1.0-py3-none-any.whl
& D:/contextvoice-data/venv/Scripts/python.exe tests/web_review/serve_review.py --port 8893
```

Use a private agent-owned T3 preview at `http://127.0.0.1:8893/console/`, snapshot first;
evaluate each separately, reload after the microphone suite's pagehide:

```javascript
await (await import('/__review/checks.mjs')).runDOMReview();
await (await import('/__review/checks.mjs')).runAudioReview();
await (await import('/__review/checks.mjs')).runMicrophoneReview();
```

To review the wheel in-browser, set `PYTHONPATH` to the verified unpacked wheel directory
from `wheel-report.json`, then launch the same fixture on port 8894. Never use this mock
server as a production launcher. Stop its process and close the agent-owned tab afterward.

Evidence under `D:/contextvoice-data/runs/review-web-console/`: `browser-report.json`,
`packaged-browser-report.json`, `wheel-report.json`, `desktop-result.png`,
`layout-320.png`, `layout-390.png`, `layout-1280.png`, `packaged-320.png`,
`textscale-320.png`. Browser-managed screenshots were moved there immediately after capture.
All measured audio/content is synthetic. New dependencies **none**; existing Python
FastAPI/httpx/uvicorn/soundfile plus Node built-ins and browser Web Audio. Spend **$0**.
Actual hardware permissions, microphone quality, FLAC interoperability beyond the prior
owner proof, native screen readers, real model residency/inference and GPU are not measured.

## Owner actions, in priority order

1. **[P1] `$impeccable harden`**: reject tracks ending during microphone startup; remove
   the executable TODO once its assertion passes and rerun synthetic races.
2. **[P1] `$impeccable colorize`**: correct only the placeholder contrast using the incumbent palette.
3. **[P2] `$impeccable harden`**: suppress stale clipboard rejection notices/focus.
4. **`$impeccable polish`**: verify those local fixes preserve task flow and focus; re-run
   `$impeccable audit` to update the score. Owners can apply these individually or together.
