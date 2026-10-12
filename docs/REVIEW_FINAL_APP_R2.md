# Independent final application review, round two

Lead closure, 21:09 CEST: the owner cancellation follow-up is integrated. The
independent NativeCleanupInterrupt assertion remains intact and its strict xfail
is removed after owner and root verification with `--runxfail`. The historical
P3 reproduction below is retained; native hardware recovery stays unmeasured.

2026-10-12; worker `review-final-app-r2`, branch `w/review-final-app-r2`, fixed
base `59e896a`. Read `TEAM.md`, `ARCHITECTURE.md`, original review `2e04227` and
owner response `FINAL_APP_FIXES.md`. Original brief: independently review Windows
lifecycle, HTTP authentication/origin/configuration and cancellation cleanup,
preserving the prior 302 acceptance cases and all 57 independent warm cases.
Round one found skipped phonetic close after ASR close failure (P2), nonfinite
duration bypass through API/CLI (P2), and non-ASCII bearer 500 (P3). Owner response
attempts both closes, preserves the first failure, validates finite limits at
all entry points, and returns generic malformed-token 401 responses.

## Outcome

All three round one findings are independently closed on `59e896a`. No new P1
or P2 reproduced. One new **P3**, narrowly involving interrupted native cleanup,
is recorded below. Production, UI and shared contracts are unchanged. The prior
web review is already integrated at `4fe1b68`; no UI review was restarted.

The authorized merge of `w/final-app-review` preserves review ancestry alongside
the fix ancestry. All 51 original review assertions passed with `--runxfail`
**before** the seven strict xfail cases were unmarked. The only original test
edits remove five decorators representing those seven parameterized cases.
Original assertions, fixtures, test names and other markers remain unchanged.
`FINAL_APP_REVIEW.md` now has a closure note above its historical evidence.

## R2-F1 — P3: interrupted native cleanup replaces request cancellation

Location: `src/contextvoice/app/worker.py:153-157`, `PipelineWorker.acall`.

Warm inference is running when its caller cancels. Shutdown is queued while the
native call still runs. Both owned native close methods subsequently raise;
the first raises a `BaseException` outside the `Exception` hierarchy. The
cancelled caller observes that native cleanup exception instead of the original
`asyncio.CancelledError`, because the cleanup-drain handler catches only
`Exception`. The close caller correctly receives the original native failure.

A controlled `NativeCleanupInterrupt(BaseException)` fake gives a deterministic
assertion failure without allowing `KeyboardInterrupt` to terminate pytest's
event loop. The initial literal `KeyboardInterrupt` probe did terminate the
test loop; the controlled fake is the committed reproduction. No actual native
interrupt or hardware behavior is inferred from this synthetic probe.

**Cleanup/admission remain correct in this reproduction:** a second warm clip
shares the original owner thread/session; repeated cancellation cannot release
the caller gate before inference and both closes finish; new admission is
rejected after shutdown queues; session exit occurs before both engine closes;
both lazy wrappers detach; the executor joins; worker residency reports closed.
The test verifies all those assertions before the final cancellation assertion.
The same combined interaction passes with ordinary `RuntimeError` and `OSError`.

Risk is cancellation reporting/control flow during exceptional native shutdown,
not a reproduced leak or admission bypass. Consider preserving caller
cancellation even for an interrupted cleanup, while leaving the shutdown caller
able to observe the original close failure. No production fix was made here.

Acceptance test:
`test_cancel_shutdown_drains_before_both_failing_native_closes[NativeCleanupInterrupt]`.
It has one strict xfail; `--runxfail` produces **1 failed, 25 deselected in 1.01 s**,
only at the final `isinstance(request_error, asyncio.CancelledError)` assertion.
All cleanup checks and teardown complete before that assertion fails.

## Independent new coverage

`tests/final_app_review_r2/` adds 26 meaningful interaction/edge cases:

- Three warm cancellation/shutdown cases with both native close methods failing,
  including the interrupted-cleanup finding. Real worker threads and events
  enforce ordering; no timing sleeps establish native completion.
- Twelve malformed-bearer combinations: UTF-8 multibyte bytes, invalid Latin-1,
  and valid/invalid duplicate credentials in both orders on three console paths.
  A matching Origin exercises authentication after origin acceptance. A receive
  hook rejects any body read. All three security headers, the complete CSP and
  generic nonsecret rejection body are checked. A valid authenticated WAV on the
  same app/event loop then reaches fake ASR exactly once and clears busy state.
- Three fractional-cap cases at 8/16/48 kHz: one extra frame is rejected for all
  three output formats even when a query tries `max_duration_seconds=nan`;
  the exact finite boundary succeeds next and produces 160 normalized samples.
- Eight CLI parsing cases cover numeric overflow, negative overflow, underflow
  to zero and signed zero on both serve and desktop, with actionable exit 2.

Existing independent tests separately check the 61-second cap, direct API
nonfinite rejection, native-style microphone start/stop failures, server auth
recovery and all prior warm-owner/cancellation behavior. Owner tests cover finite
validation at server, recorder, controller, desktop and context-age/byte-limit
entry points. Those tests remain unchanged and were rerun, not reimplemented.

## Measured verification

All runs use the shared Python 3.12 venv, this worktree's `src` via `PYTHONPATH`,
absent dotenv, offline model flags, disabled visible CUDA and a zero LLM budget.
No candidate-root override is set.

- Original independent suite before removing markers, `--runxfail`:
  **51 passed in 1.62 s** (`original-r2.txt`).
- Prior `tests/app_review tests/app tests/web_bridge`:
  **352 passed in 6.74 s** (`prior-r2.txt`): 302 historical cases plus the owner's
  50 new implementation cases. All 57 independent app review cases are included.
- Combined prior, original final review and new round two suites:
  **428 passed, 1 strict xfailed in 9.65 s** (`combined-r2.txt`), 429 distinct cases.
  New independent cases contribute 25 passes and one explicit known failure.
- Exact new finding with `--runxfail`: **1 failed, 25 deselected in 1.01 s**
  (`finding-r2.txt`); intended behavioral failure, no setup/teardown failure.
- Scoped Ruff lint/format checks and `git diff --check` pass.

Logs: `D:/contextvoice-data/runs/review-final-app-r2/`. Test timings are not model
latency or hardware cleanup measurements. The suite is not claimed all-green.

## Reproduction and boundaries

```powershell
Set-Location C:/Users/senni/contextvoice-wt/review-final-app-r2
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_ENV = 'D:/contextvoice-data/runs/review-final-app-r2/absent.env'
$env:OPENROUTER_BUDGET_USD = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:TEMP = 'D:/contextvoice-data/runs/review-final-app-r2'
$env:TMP = $env:TEMP
Remove-Item Env:CONTEXTVOICE_REVIEW_APP_ROOT,Env:CONTEXTVOICE_REVIEW_POLISH_ROOT -ErrorAction SilentlyContinue
$reviewPython = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $reviewPython -B -m pytest tests/final_app_review_r2 tests/final_app_review tests/app_review tests/app tests/web_bridge -q -rx -p no:cacheprovider --basetemp "$env:TEMP/reproduce-combined"
& $reviewPython -B -m pytest tests/final_app_review_r2 --runxfail -k NativeCleanupInterrupt -q -p no:cacheprovider --basetemp "$env:TEMP/reproduce-finding"
& $reviewPython -B -m ruff check --no-cache tests/final_app_review tests/final_app_review_r2
& $reviewPython -B -m ruff format --check --no-cache tests/final_app_review tests/final_app_review_r2
```

The exact finding command intentionally exits 1. New tests use in-process ASGI
and fake engines only. Socket connections are denied except stdlib Windows
asyncio wakeup socketpairs. The unchanged original tests additionally register
their ephemeral loopback mock HTTP listeners. No external network, hardware,
models, GPU work, microphone, OS clipboard/paste, UI/browser, paid calls,
dependencies, shared-file edits, root writes or pushes. All review outputs remain
in the assigned worktree or under D:. **Spend $0; new deps none; shared requests
none.**

Real native hardware cleanup remains **unmeasured**, including a resource whose
own close fails. Wrapper detachment cannot establish native release. Manual
microphone/key timing, focus and OS paste/clipboard behavior, model accuracy,
production latency and GPU recovery also remain **unmeasured**. Prior manual
focus/atomic check-to-paste limitations remain as documented in `REVIEW_APP3.md`.
