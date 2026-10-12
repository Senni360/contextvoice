# Final application fixes

## Release privacy follow-up

Read independent privacy report/test at `w/release-privacy` commit `8f14b51`
read-only. Its unchanged HTTP assertion reproduced the synthetic default-value
leak against this implementation source: **1 failed in 0.83 s** with
`--runxfail` (`privacy-baseline.txt`). No real credential was used.

`_invoke` now constructs binding errors using only missing required ASCII
parameter names or fixed named-argument guidance. It never formats the full
signature, defaults, annotations, supplied values or binding exception text.
TypeError/ValueError during signature inspection gets fixed safe guidance too.
Errors suppress exception chaining so formatted tracebacks do not echo custom
inspection/binding payloads. Valid component invocation and actionable audio
validation remain unchanged. Arbitrary exceptions raised inside an extension
remain subject to the existing trusted-extension/error boundary; no broader
extension sandbox or privacy guarantee is claimed.

Verification with this worker's `PYTHONPATH`, zero budget and the existing
offline boundaries:

- Unchanged independent privacy assertion, `--runxfail`: **1 passed in 0.59 s**
  (`privacy-fixed.txt`).
- All prior independent app/review suites, including round two with
  `--runxfail`: **429 passed in 10.28 s** (`privacy-prior.txt`).
- Three new signature privacy guards plus the prior normal-execution
  cancellation guard: **4 passed in 0.22 s** (`privacy-guards.txt`). Defaults,
  annotations and supplied values have a repr that must never execute; custom
  inspection/binding messages stay absent from formatted tracebacks.
- **434 distinct passing cases**; scoped Ruff lint/format and whitespace pass.

No independent files or markers changed. No rebase: this follow-up retains
`5bde6c9` and its complete earlier fixes as ancestors. The cancellation patch
is byte-for-byte unchanged. ROOT owns marker closure, integration and pushes.
Spend $0; new dependencies/assets/shared-file changes none.

Using the environment from the reproduction section below:

```powershell
& $fixPython -B -m pytest C:/Users/senni/contextvoice-wt/release-privacy/tests/release_privacy/test_error_boundary.py `
  --runxfail -q -p no:cacheprovider --basetemp "$env:TEMP/privacy-repro"
& $fixPython -B -m pytest tests/app/test_final_fixes.py `
  -k 'normal_acall or signature_errors or invalid_component_diagnostic' `
  -q -p no:cacheprovider --basetemp "$env:TEMP/privacy-repro-guards"
```

## Round two cancellation follow-up

Read independent review `3d75f11`, `docs/REVIEW_FINAL_APP_R2.md` and its exact
test in `C:/Users/senni/contextvoice-wt/review-final-app-r2` read-only.
R2-F1 reproduced against this worker's source with `--runxfail`:
**1 failed, 25 deselected in 1.03 s**, at the final cancellation-outcome assertion
after both engine cleanup, admission drain, residency and executor checks passed.

The fix changes only the warm cleanup-drain exception handler inside the existing
`except asyncio.CancelledError` path: a native cleanup `BaseException` cannot
replace the already pending request cancellation. Repeated task cancellation
still continues draining the native work. Normal admission, inference, the first
drain, `_finish`, and `Pipeline.close` remain unchanged. The close caller still
receives the first native close failure; the cancelled request still receives
its original `CancelledError` after cleanup completes. No fresh cancellation
is swallowed by a new catch around normal execution.

The exact unchanged independent assertion now gives **1 passed, 25 deselected in
0.71 s** with `--runxfail`. One new implementation test verifies that an
uncancelled `acall` still propagates the identical native `BaseException`:
**1 passed in 1.15 s**. No independent marker, assertion, fixture or report was
edited. ROOT owns the marker removal and independent closure note.

After rebasing onto latest main `1136d8f`, the unchanged round two review
worktree's `tests/app_review tests/app tests/web_bridge tests/final_app_review
tests/final_app_review_r2` all pass with this worker's source and `--runxfail`:
**429 passed in 8.29 s**. This includes every one of the **403 prior cases** and
all 26 new independent interaction cases. The new normal-execution guard test
passes separately, making **430 distinct passing cases**. Scoped Ruff lint and
format checks and `git diff --check` pass.

Main did not contain original fix `59e896a` as an ancestor, so the requested
rebase necessarily rewrote that commit on this worker branch. Original
`59e896a` remains an ancestor of the unchanged `w/review-final-app-r2` branch;
ROOT can retain it through final review integration. This worker made no
merges or pushes.

Round two logs live under the same D: run directory: `r2-baseline.txt`,
`r2-findings-fixed.txt`, `r2-normal-fixed.txt`, `r2-final-combined.txt`, and
`r2-final-normal.txt`. The same zero-spend, offline, hardware-free boundaries
below apply. With the environment from the reproduction section below:

```powershell
$r2Tests = 'C:/Users/senni/contextvoice-wt/review-final-app-r2/tests'
& $fixPython -B -m pytest "$r2Tests/final_app_review_r2" --runxfail `
  -k NativeCleanupInterrupt -q -p no:cacheprovider --basetemp "$env:TEMP/r2-repro-finding"
& $fixPython -B -m pytest "$r2Tests/app_review" "$r2Tests/app" "$r2Tests/web_bridge" `
  "$r2Tests/final_app_review" "$r2Tests/final_app_review_r2" --runxfail `
  -q -p no:cacheprovider --basetemp "$env:TEMP/r2-repro-combined"
& $fixPython -B -m pytest tests/app/test_final_fixes.py -k normal_acall `
  -q -p no:cacheprovider --basetemp "$env:TEMP/r2-repro-normal"
```

2026-10-12; implementation worker `final-app-fixes`, branch `w/final-app-fixes`.
Read `TEAM.md`, `ARCHITECTURE.md`, and independent review `2e042272` in
`C:/Users/senni/contextvoice-wt/final-app-review` without editing its files.
Changes are restricted to `src/contextvoice/app/`, `tests/app/`, and this report.
No UI or shared-contract changes. ROOT owns integration and pushes.

## Changes

- F1: `Pipeline.close` attempts both owned lazy engine closes under its existing
  lifetime guard, then rethrows the first failure with its traceback. Each lazy
  wrapper detaches its instance in `finally`, even when native close fails.
  Injected engines remain caller-owned. Worker shutdown still drains admission,
  exits residency, closes on the model owner thread, and shuts down the executor.
  If session exit and pipeline cleanup both fail, session exit remains the
  original reported exception while both engine closes are attempted.
- F2: one finite, positive duration validator covers server configuration,
  microphone construction, push-to-talk deadlines, and `run_desktop` before
  hardware imports or resource creation. `ConfigurationError` is both a
  `ValueError` for direct callers and a `PipelineError` for the unchanged CLI,
  giving `serve`/`desktop --max-seconds nan/inf` an actionable error and exit 2.
  Server byte limits require positive integers; `PipelineOptions` validates a
  finite nonnegative context age before creating a pipeline. Zero cache age
  remains supported.
- F3: non-ASCII or duplicate Authorization headers produce the normal generic
  401 JSON response, including console security headers, without consuming the
  request body. Valid ASCII credentials still use constant-time comparison.
  Explicit configured tokens must be nonempty visible ASCII; use `None` to
  disable authentication. Configuration errors never include token contents.

## Verification

All runs used the shared Python 3.12 venv and **this implementation worktree's
source** through `PYTHONPATH`, never the independent review's production source.
The independent test files and strict xfail markers are unchanged.

- Before changes, the exact independent findings with `--runxfail` reproduced
  **7 failed, 44 deselected in 1.32 s**: skipped phonetic close, two nonfinite
  server caps, two successful invalid CLI launches, a NaN cap admitting 976,000
  samples / 61 seconds, and non-ASCII bearer 500.
- After changes, the same unchanged assertions with `--runxfail`:
  **7 passed, 44 deselected in 0.96 s**.
- Unchanged independent-worktree prior acceptance suites
  `tests/app_review tests/app tests/web_bridge`: **302 passed in 6.13 s**.
- Full unchanged `tests/final_app_review --runxfail`: **51 passed in 1.63 s**.
- New `tests/app/test_final_fixes.py`: **50 passed in 0.68 s**. Coverage includes
  both engines failing independently/together, session exit failure precedence,
  owner-thread and guard assertions, instance detachment, closed admission and
  executor teardown; all duration entry points; byte limits; context ages;
  malformed configured tokens and raw ASGI bearer rejection without body reads
  or secret logging.
- After rebasing onto main `4fe1b68` (review closure, including web hardening),
  the combined unchanged review suites plus the new implementation tests with
  `--runxfail`: **403 passed in 8.02 s**. The branch is clean and its six-file
  diff remains inside the assigned ownership paths. Independent review files
  still match review commit `2e042272` byte-for-byte.
- Scoped Ruff check passes for `src/contextvoice/app tests/app`; format check
  and `git diff --check` pass.

These are **403 distinct passing cases**, with the seven finding assertions
also run separately. Logs are in `D:/contextvoice-data/runs/final-app-fixes/`:
`baseline.txt`, `findings-fixed.txt`, `prior-fixed.txt`, `review-fixed.txt`,
`new-tests-fixed.txt`, and `rebased-combined.txt`. Timings measure test execution,
not inference speed.

## Reproduction

```powershell
Set-Location C:/Users/senni/contextvoice-wt/final-app-fixes
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_ENV = 'D:/contextvoice-data/runs/final-app-fixes/absent.env'
$env:OPENROUTER_BUDGET_USD = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:TEMP = 'D:/contextvoice-data/runs/final-app-fixes'
$env:TMP = $env:TEMP
Remove-Item Env:CONTEXTVOICE_REVIEW_APP_ROOT,Env:CONTEXTVOICE_REVIEW_POLISH_ROOT `
  -ErrorAction SilentlyContinue
$fixPython = 'D:/contextvoice-data/venv/Scripts/python.exe'
$reviewTests = 'C:/Users/senni/contextvoice-wt/final-app-review/tests'
& $fixPython -B -m pytest "$reviewTests/final_app_review" --runxfail `
  -k 'non_ascii or close_attempts or duration_config or invalid_duration or nan_config' `
  -q -p no:cacheprovider --basetemp "$env:TEMP/reproduce-findings"
& $fixPython -B -m pytest "$reviewTests/app_review" "$reviewTests/app" `
  "$reviewTests/web_bridge" "$reviewTests/final_app_review" --runxfail `
  -q -p no:cacheprovider --basetemp "$env:TEMP/reproduce-review"
& $fixPython -B -m pytest tests/app/test_final_fixes.py `
  -q -p no:cacheprovider --basetemp "$env:TEMP/reproduce-new"
& $fixPython -B -m ruff check --no-cache src/contextvoice/app tests/app
& $fixPython -B -m ruff format --check --no-cache src/contextvoice/app tests/app
```

## Limits

Spend **$0**; no new dependencies or shared-file requests. No real models, GPU,
microphone, OS clipboard, cloud, external network, merges, or pushes. The
independent suite's actual HTTP uses its explicitly permitted loopback mock
listener; implementation tests use fake components and raw ASGI.

A native resource whose own close raises cannot be guaranteed released merely
by detaching its wrapper. The failure is propagated after the other engine has
its cleanup opportunity. Real native/GPU resource recovery, hardware behavior,
model quality, and production latency remain unmeasured. Historical desktop
focus/paste limitations remain unchanged.
