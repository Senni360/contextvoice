# Sprint 2 console: uncertainty review

The existing `/console/` now keeps heard wording in the plain-copy draft whenever
a span offers a different candidate. This includes a single candidate that differs
from heard text. Each review row shows heard text, available timing, distinct
suggestions, source and heuristic score. Scores are not probabilities.

After transcription, the first review row receives focus. `A` accepts its first
displayed suggestion; `K` keeps heard wording; `1`–`9` choose displayed suggestions.
Each decision advances focus to the first remaining unreviewed row. Shortcuts only
operate inside a focused review row and ignore modifiers, repeats, composition and
typing fields. Buttons work with pointer, Tab and Enter/Space. Pressing a previously
reviewed choice changes that choice. **Keep all remaining heard wording** resolves
only pending rows, preserving accepted suggestions.

The displayed plain draft and **Copy plain** always agree. Pending rows remain
heard text even if copied before review is complete; copy feedback says how many
remain. A wording decision explicitly switches to Plain and announces the updated
copy draft. Annotated and optional Resolved formats remain original server outputs;
their copy buttons and notes identify that these exclude plain-review decisions.
No automatic copy, paste or new inference call occurs during review. Existing
clipboard stale-promise protection and media cancellation/disposal remain intact.

Local/cloud policy is shown beside Transcribe and in Service readout from health
`local_only`. Cloud permission is labeled **usage not reported**; absent/failed
health stays unknown. Existing server options and result stage statuses remain
visible. This contract does not report request-specific cloud use, so the UI does
not claim it. Optional decision metadata is not required or interpreted.

## Run (PowerShell)

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-web-ux
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\s2-web-ux\src'
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli serve --host 127.0.0.1 --port 8765 --asr whisper --warm-model
```

Open `http://127.0.0.1:8765/console/`. Use existing local model dependencies;
this worker did not run inference, load secrets, install packages or modify server
code. The existing console cannot authenticate to a token-enabled API.

Offline checks:

```powershell
node --test tests/web/*.test.mjs
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/web --basetemp D:\contextvoice-data\tmp\s2-web-ux-20261013-review2 -q
```

Use a fresh worker-specific basetemp on subsequent runs; pytest clears it.

Mock browser checks, no model/GPU/network service required:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe tests/web/serve_mock.py --port 8878
```

Open `http://127.0.0.1:8878/console/` in Helium. Evaluate in that tab:

```javascript
const checks = await import('/checks.mjs');
await checks.runDOMChecks();
await checks.runReviewDOMChecks();
await checks.runHardeningDOMChecks();
// Reload the page after this pagehide check, then evaluate:
await (await import('/checks.mjs')).runSyntheticMicChecks();
```

Reload before each full rerun; `runDOMChecks` expects the initial empty workspace.
Repeat `runReviewDOMChecks` after resizing to 390 × 844.

## Verified and limits

- 31 Node tests pass (7 new review-state tests); scoped pytest wrapper: 1 pass.
- Helium desktop 1280 × 800: 28 general, 15 review, 10 clipboard/contrast and
  5 synthetic-microphone assertions pass. Mobile 390 × 844: 15 review assertions
  pass. Stop, Cancel and pagehide close all 3 synthetic capture contexts/streams.
- Long unbroken identifiers at 320 × 740: no horizontal overflow. Review body
  contrast minimum 12.20:1; detail contrast minimum 5.12:1; choice target minimum
  height 67px. Visual review checked the incumbent paper/green console styling.
- Console diagnostics contained only deliberately induced HTTP 401/503 fixture
  errors; no unexpected JavaScript errors observed.
- Real microphone, acoustic accuracy, model/cloud use and end-to-end latency are
  **unmeasured**. Synthetic fixtures validate UI behavior, not speech quality.
- Decisions live only in this browser result and reset on new audio/transcription.
  Reviewed plain output joins spans with single spaces, matching RichTranscript's
  plain contract; whitespace within each span is preserved. With no distinct
  suggestions, exact server plain text is retained. No server decision persistence.
- No new dependencies or shared-file change requests. Only `web/`, `tests/web/`
  and this document changed.
