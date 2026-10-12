# Final application fixes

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
