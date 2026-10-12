# Independent final console verification

Verified 2026-10-12, Europe/Amsterdam, before the 20:35 deadline, on branch
`w/final-console-check`, baseline `9a61863` (review closure plus web hardening).
No production file was edited. There are no blocking findings within this synthetic scope.

## What was actually exercised

The hidden loopback fixture serves this checkout's unmodified `web/` through the
production `contextvoice.app.server.create_app`. Requests traverse the actual HTTP
audio decoder, admission gate, native worker, `Pipeline`, normalization, context
cache, and result serialization. Only ASR, collector, and fusion are injected
deterministic fixtures. ASR receives and records normalized samples; fusion produces
shared `RichTranscript` spans with two alternatives. This is stronger integration
coverage than replacing the HTTP API or the whole pipeline with canned JSON, but
does not measure acoustic recognition or real fusion quality.

The browser was the T3 collaborative Helium preview, an owned incognito/background
tab. `preview_status` preceded `preview_open`. Tested CSS viewports were desktop
1440 x 1000 and mobile 390 x 844. Mobile width is responsive emulation using the
desktop browser, not acceptance on an actual phone. The Chromium-compatible user
agent advertises Chrome/154; no separate Google Chrome process was launched.

## Results

- **31/31 integrated DOM/HTTP assertions at each viewport** (62 total).
  One-second stereo 48 kHz upload is prepared locally, then explicit Transcribe
  sends raw WAV to the production server. Fake ASR receives 16,000 mono float32
  frames. Preparing audio performs no transcription or clipboard write.
- Exact **60-second** stereo 48 kHz upload decodes/resamples in Web Audio and
  reaches fake ASR as **960,000 mono float32 frames**. A **61-second** upload is
  rejected locally, leaves usable controls, and sends no transcription. A deliberate
  direct HTTP bypass also returns **422 before ASR**.
- Repository `C:\synthetic project\x&y#z` survives query encoding and reaches the
  injected collector through the actual context cache.
- Cancelling context refresh while the native collector is running preserves the
  worker gate; `/health` remains busy and UI write controls disable. After draining,
  controls recover, the cancelled response cannot replace cancellation feedback,
  and a new explicit refresh returns production status `refresh · 1 terms`.
- Selecting `use state` changes plain text without a model/HTTP call; annotated
  text retains `useState 0.90 | use state 0.40`. Copy invokes an in-memory
  `navigator.clipboard.writeText` fixture with the selected view. There are exactly
  three explicit Copy calls per run, including the deliberately delayed rejection.
  The stale rejection cannot overwrite a newer view or feedback. An additional
  T3 `preview_click` on the visible mobile Copy button wrote the expected plain
  text once to a synthetic clipboard and displayed `Copied`.
- **5/5 pending-worklet regression assertions at each viewport** (10 total).
  Synthetic oscillator stream ends while `audioWorklet.addModule` is gated. Before
  the gate resolves, the UI is idle and capture resources close. A newer upload is
  prepared before releasing the obsolete startup; its audio and notice survive.
  No transcription occurs. Producer/capture contexts and tracks are cleaned up.
- Placeholder computed contrast is **5.8037:1**, foreground `rgb(96,100,89)` on
  `rgb(251,250,246)`, opacity **1**, at both widths (2 assertions).
- Seven actual assets respond successfully with production CSP and `nosniff`.
  There are no CSP violations, application `console.error` calls, uncaught errors,
  or unhandled promise rejections. Snapshot console diagnostics include expected
  **HTTP 422 resource errors** from deliberate oversized direct requests (one per
  completed run plus the earlier harness attempt). Context aborts produce expected
  `net::ERR_ABORTED` network entries. Do not describe the raw console as empty.
  The first navigation raced server startup and returned `ERR_CONNECTION_REFUSED`;
  after verifying the listener, the retry succeeded. All application assets loaded.
- No horizontal page overflow at either tested width. Current design screenshots
  were visually inspected; desktop has two columns, mobile stacks panels and keeps
  Copy/format/alternative controls within the viewport. This was verification,
  not a redesign or a full accessibility audit.
- **2/2 pytest integration tests**, latest run 0.72 s: exact checkout import and
  byte-for-byte assets/CSP; real pipeline 60/61-second boundary before ASR.
  Ruff check, Node syntax check, and `git diff --check` passed.

## Provenance and evidence

The fixture reported production import
`C:\Users\senni\contextvoice-wt\final-console-check\src\contextvoice\app\server.py`
and asset directory `C:\Users\senni\contextvoice-wt\final-console-check\web`.
The pytest asset check compares every served asset with these exact repo bytes.
Asset SHA256 manifest and raw JSON evidence are under
`D:/contextvoice-data/runs/final-console-check/`: `desktop.json`, `mobile.json`,
`regressions.json`, `desktop-regressions.json`, `tool-copy-click.json`,
`browser-diagnostics.json`, `assets-sha256.json`, and server logs.

Screenshots: [desktop](D:/contextvoice-data/runs/final-console-check/desktop-current.png),
[mobile top](D:/contextvoice-data/runs/final-console-check/mobile-top.png),
[mobile review](D:/contextvoice-data/runs/final-console-check/mobile-review.png).
Desktop snapshot PNG is 1280 x 889 although CSS layout/evaluation uses 1440 x 1000;
mobile PNGs are 780 x 1688 for a 390 x 844 CSS viewport. Screenshots are viewport
captures, not full-page exports. The desktop screenshot follows the deliberate
track-end regression and therefore retains that synthetic microphone-ended note.

The first harness run expected mock-style `refreshed`, while the real context cache
returns `refresh`; the check was corrected to the production contract and passed.
This required no application change. Do not count the incomplete attempt as a pass.

## Reproduce and limits

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/final-console-check/src;C:/Users/senni/contextvoice-wt/final-console-check'
& 'D:/contextvoice-data/venv/Scripts/python.exe' -m pytest tests/final_console_check -q
& 'D:/contextvoice-data/venv/Scripts/python.exe' scripts/final_console_check.py --port 18935
```

Open `http://127.0.0.1:18935/console/` in an owned Helium tab. At each viewport,
evaluate `await (await import('/__final/checks.mjs')).run()`; separately evaluate
`trackEndCheck()` and `placeholderCheck()` from the same module. Reload before a
new integrated run. `run()` installs in-memory clipboard/mic/execCommand sentinels
and restores them afterward. The track test supplies an oscillator MediaStream,
never calls the real permission API, and releases resources in `finally`.

Spend **$0**; new dependencies **none**; shared-file change requests **none**.
No real GPU, acoustic model, microphone, OS clipboard, autopaste, LLM, or external
network service was used. The fixture denies outbound socket connections. Browser
traffic was to loopback only. Real hardware permissions, recognition accuracy,
mobile hardware, clipboard permissions, and OS delivery remain unmeasured.
Only the owned browser tab and fixture server processes were closed after checks.
