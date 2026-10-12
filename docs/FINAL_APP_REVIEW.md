# Independent final application review

## Round two closure, 2026-10-12

Independent worker `review-final-app-r2` reviewed owner fix `59e896a` and merged
`w/final-app-review` with a merge commit, preserving both review and fix ancestry.
All **51 original review cases passed with `--runxfail` in 1.62 s** before any
markers changed. The seven finding cases therefore have their strict xfail
markers removed; every original behavioral assertion and fixture is unchanged.
F1, F2 and F3 below are **closed on the fixed source**. The rest of this report
is retained as historical reproduction evidence, not the current defect status.

Round two combined evidence: **428 passed, 1 strict xfailed in 9.65 s**. This
includes the prior 302 application acceptance cases, 50 implementation cases,
51 original independent final cases, and 26 new independent round two cases.
The new xfail is a narrow P3 cancellation-precedence edge involving a native
cleanup `BaseException`; it does not reopen skipped engine cleanup or early
admission release. See `REVIEW_FINAL_APP_R2.md` for reproduction and limits.
Real native hardware cleanup, microphone behavior and OS paste remain unmeasured.

2026-10-12; worker `final-app-review`, branch `w/final-app-review`, base
`64fbba9`. Read `docs/TEAM.md`, `docs/ARCHITECTURE.md`, both prior
`REVIEW_APP*` reports and `WEB_BRIDGE.md`. `WEB_SECURITY.md` is absent in
this snapshot. The CDN documentation fix `54ac0c4` is an ancestor of this
base and is independently checked below. Own changes are restricted to
`tests/final_app_review/` and this report. Production and prior acceptance
tests/reports are unchanged. UI findings belong to web-hardening and were
not duplicated.

## Outcome

No new P1 reproduced. Two P2 error-path defects need owner attention before
claiming complete cleanup and fail-closed configuration; one P3 HTTP rejection
defect is also reproduced. These do not reopen prior shutdown cancellation,
clipboard restoration, repeated cancellation drain or owner-thread residency
findings. No real hardware/model behavior or accuracy is inferred from fakes.

## New findings

### F1 — P2: first engine close failure skips remaining owned engine cleanup

Location: `src/contextvoice/app/pipeline.py:543`, `Pipeline.close`, and its
`_LazyEngine.close` helper at line 243. Worker `_finish` is at
`src/contextvoice/app/worker.py:162`.

Independent fake ASR and phonetic engines are assembled through the actual
`create_pipeline` custom component path. Both load on the worker thread during
one transcription. The ASR's native `close` raises. Observed close events:
**ASR close: 1; phonetic close: 0**. Both lazy engine instances remain attached,
including the phonetic fake's unreleased resource. The worker reports closed,
rejects new work, and its executor thread exits; those guarantees still pass.
The loop in `Pipeline.close` exits at the first exception, so the second owner
never gets its cleanup opportunity. This extends beyond the prior test that
replaced the entire pipeline close with a failing callable.

Risk: an embedded app/server shutdown can retain the other owned model/native
resource after the worker is permanently closed. Actual VRAM retention is
**not measured**. A standalone process exit can reclaim process resources.

Request to app owner: attempt cleanup of every owned engine on its owner thread
under the existing lifetime guard, preserving the original failure afterward.
Review how failed lazy instances are detached safely; a failed resource's own
cleanup cannot be guaranteed merely by clearing its wrapper reference.

Reproduction:
`test_close_attempts_every_owned_engine_when_first_native_close_fails`.

### F2 — P2: non-finite duration configuration silently disables the cap

Location: `src/contextvoice/app/server.py:77`, `create_app` limit validation;
CLI `serve --max-seconds` accepts arbitrary floats.

`NaN <= 0` and `inf <= 0` are false, so both values pass the current positivity
check. The later duration comparison also never rejects for NaN or infinity.
Independent actual ASGI request: a **61-second, 976,000-sample WAV** receives
**200** and reaches fake ASR under a NaN cap. The same duration receives **422**
before inference under the default 60-second cap. CLI tests intercept only
`uvicorn.run`, demonstrating that both `--max-seconds nan` and `inf` start the
application instead of returning a configuration error.

This requires bad server-owned configuration; HTTP query parameters cannot grant
the setting. The separate default 32 MiB upload cap remains in force. Neither a
default-config bypass nor unbounded model execution was demonstrated.

Request to app/CLI owner: reject non-finite limits before constructing/listening,
with an actionable configuration error. Apply the same finite-value rule to
desktop recording deadlines where appropriate.

Reproductions: `test_server_duration_config_rejects_non_finite_values` (2),
`test_cli_invalid_duration_fails_before_starting_listener` (2), and
`test_nan_config_cannot_silently_admit_audio_beyond_default_cap` (1).

### F3 — P3: non-ASCII bearer header causes HTTP 500 instead of 401

Location: `src/contextvoice/app/server.py:126`, bearer `compare_digest`.

A real CPU-only Uvicorn/h11 listener receives raw HTTP
`Authorization: Bearer <0xff>` on `/console/`. Starlette decodes header bytes
as Latin-1; Python's string `secrets.compare_digest` rejects non-ASCII input
with `TypeError`. Observed response: **500**, desired rejection: **401**.
The middleware also misses its normal console security-header path on this
exception. A subsequent correctly authenticated `/health` request returns
**200**, and ASR calls remain **0**. No token leak, authorization bypass, or
persistent server failure was reproduced.

Request to app owner: validate/reject malformed bearer values before comparison,
or compare consistently encoded bytes; validate configured tokens too. Keep
rejection responses inside the normal middleware header path.

Reproduction: `test_non_ascii_bearer_is_rejected_without_http_server_error`.

## Acceptance evidence and independent coverage

Before adding review tests, unchanged
`tests/app_review tests/app tests/web_bridge`: **302 passed in 7.65 s**.
All **57 prior independent review cases** run on this merged snapshot, including
the formerly optional warm candidate. No marker or prior report was edited.
Log: `prior-evidence.txt`.

New tests use fresh fake engines/collectors and cover:

- Actual local HTTP auth/origin/transcription and server lifespan shutdown;
  invalid bearer recovery on a separate local listener.
- Sixteen wrong ASCII credential/route combinations; console security headers
  on three rejection routes; schema access with interactive CDN docs disabled.
- Five direct ASGI auth/origin/duplicate or malformed authority rejections with
  a receive hook that fails if the audio body is ever consumed.
- Generic collector failure and admission recovery; non-finite result metadata
  producing a generic JSON serialization 500, followed by successful inference.
- Twelve malformed JSON/output combinations in RemoteTranscriber, malformed
  JSON syntax, and disabled redirects. Private response text never becomes a
  returned transcript in these failures.
- Fake microphone native start/stop errors still close and detach the stream;
  duration rejection stays lazy; multi-engine owner shutdown failure as above.

Known failures use **strict xfail** only on their behavioral acceptance tests.
`--runxfail` must reproduce the failures; after owner fixes, XPASS forces marker
review. This report does not label the suite all-green while those defects remain.

Final combined run: **346 passed, 7 strict xfailed in 8.18 s** (353 cases).
New review coverage is **44 passing + 7 strict xfailed** (51 cases); the original
302 cases remain passing. Log: `final-verified.txt`.

Exact findings with `--runxfail`: **7 failed, 44 deselected in 1.34 s**.
Each failure is the intended behavioral assertion: 500 versus 401; zero versus
one phonetic close; absent finite-value rejection (2); CLI success 0 versus
configuration error 2 (2); and 200 for 976,000 samples under NaN.
No setup/prerequisite or teardown failure was observed. Log:
`findings-verified.txt`.

Scoped Ruff check and format check pass for all three Python files;
`git diff --check` passes. Diff checks confirm production, original
`tests/app_review/`, and both historical reports are unchanged. Logs live in
`D:/contextvoice-data/runs/final-app-review/`. Timings measure tests, not
production transcription latency.

## Reproduce and limits

```powershell
Set-Location C:/Users/senni/contextvoice-wt/final-app-review
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_ENV = 'D:/contextvoice-data/runs/final-app-review/absent.env'
$env:OPENROUTER_BUDGET_USD = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:TEMP = 'D:/contextvoice-data/runs/final-app-review'
$env:TMP = $env:TEMP
$reviewPython = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $reviewPython -B -m pytest tests/final_app_review tests/app_review tests/app tests/web_bridge `
  -q -rx -p no:cacheprovider --basetemp D:/contextvoice-data/runs/final-app-review/reproduce
& $reviewPython -B -m pytest tests/final_app_review --runxfail `
  -k 'non_ascii or close_attempts or duration_config or invalid_duration or nan_config' `
  -q -p no:cacheprovider --basetemp D:/contextvoice-data/runs/final-app-review/reproduce-findings
& $reviewPython -B -m ruff check --no-cache tests/final_app_review
& $reviewPython -B -m ruff format --check --no-cache tests/final_app_review
```

Remove any prior `CONTEXTVOICE_REVIEW_APP_ROOT`/`CONTEXTVOICE_REVIEW_POLISH_ROOT`
override before running; the measured runs had neither. The intentional exact
findings run returns a failing exit code on this base.

Boundaries deny external connections, LLM calls, unmocked component loading and
native Windows clipboard API construction. Only each test's registered ephemeral
`127.0.0.1` mock-server port and stdlib asyncio wakeup socketpairs are allowed.
Actual loopback HTTP is local test transport, with synthetic WAVs and fake ASR.
All servers/connections/model executor threads are closed or joined by teardown.
No browser was needed or opened. Missing dotenv avoids production keys; offline
locks and temp output stay under D:. No installs, production edits, main writes,
pushes, real models/GPU/mic/OS clipboard, external network or paid calls.

**Spend $0; new dependencies none; shared-file requests none.** Requested fixes
belong to the app owner; this reviewer made no production changes. Real Windows
hardware failures, GPU cleanup, actual microphone/key timing, rich OS clipboard
formats, model quality and inference performance remain unmeasured. Prior focus
and atomic check-to-paste limitations are preserved in `REVIEW_APP3.md`.
