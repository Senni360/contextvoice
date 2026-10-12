# Independent application review, round 2

2026-10-12, worker `w/review-app2`. Owned changes: this report and
`tests/app_review/` only. Read `docs/TEAM.md` and `docs/ARCHITECTURE.md` fully.
Initial base `8c033e6`; clean rebase onto lead main `ddf06fb` after CUDA engine
fixes. Integration `f561bd1` and polish `50d47c6` docs/source inspected read-only.
Integration implementation is merged; polish and guarded fusion are not on this
main snapshot. No application/shared source changed or worker branches merged.

## Ranked findings

### 1. R1 — P1: shutdown requested during paste wait still permits Ctrl+V

Location: `app/desktop.py`, `PushToTalk._finish`, `PushToTalk.close`,
`ClipboardPaster.deliver` (also reproduced on polish).

`_finish` holds the controller RLock during `deliver`, including the modifier
wait. `close` needs that lock before setting `_closed`. Exact event-coordinated
trigger: delivery reaches its injected key-state check; another thread reaches
close's lock acquisition; then keys become released. Observed: **one clipboard
write and one Ctrl+V after close was requested**. Close eventually returns and
state is closed. This is a shutdown-request race, not paste after close returns.
Close during ordinary native inference suppresses print/paste on polish and
passes separately.

Remedy: set a thread-safe cancellation event before waiting on the delivery
lock; check it during the modifier wait and immediately before clipboard/key
effects, preserving final-delivery synchronization. Reproduction:
`test_close_request_during_modifier_wait_must_cancel_pending_paste`.

### 2. R3 — P1 integration blocker: conservative config uses legacy replacement

Location: polish `app/pipeline.py`, `_builtin_fusion`; main `fusion/config.py`.

Polish sets/reports `fusion_mode="conservative"`, but when installed FusionConfig
lacks `mode`, `_builtin_fusion` invokes legacy fusion without that policy.
Default hints OFF plus actual merged fusion and fake ASR: **“use state” becomes
`useState`; “click house” becomes `ClickHouse`**. Two deterministic failures
with explicit context terms and no model/LLM. ASR hints OFF does not disable
this downstream rewrite.

The docs correctly condition heard-first behavior on the fusion-policy merge;
the health/config value alone does not prove it. This confirms an existing
owner-policy dependency, not a new hint regression. Remedy: integrate guarded
fusion before claiming safe defaults, or fail closed/report unavailable policy
when conservative mode cannot be honored. Reproduction:
`test_advertised_default_conservative_policy_retains_common_language` (two cases).

### 3. R2 — P2: aborted paste leaves the previous clipboard overwritten

Location: `app/desktop.py`, `ClipboardPaster.deliver` (also on polish).

After copy, a final focus/modifier check can return False. For window change,
control change and modifier press during copy: **zero key pastes, False return,
clipboard holds new transcript instead of previous user contents**. Early guards
correctly avoid all copy. Successful paste deliberately leaves transcript on
clipboard as documented; this finding concerns an aborted attempt.

Remedy: capture previous clipboard/sequence through injectable hooks; on abort
restore only if clipboard still belongs to this attempt. Do not overwrite a
concurrent user's new contents. Consider non-text formats/read failure explicitly.
Reproduction: `test_aborted_after_copy_restores_original_clipboard` (three cases).

### 4. R4 — P2: repeated cancellation releases HTTP admission before native completion

Location: `app/worker.py`, `PipelineWorker.acall`; `app/server.py` gate scope.

First cancellation enters a second shielded wait; second cancellation interrupts
it and propagates while native Future is running. Actual route-endpoint test:
block fake inference, cancel once (health busy True), cancel again (**health busy
False while inference remains blocked**). Uses an in-memory Starlette Request,
not a live server. Single cancellation passes separately.

Dedicated executor still serializes engines; no concurrent inference/context
leakage demonstrated. Admission/busy reporting is wrong and requests can queue
behind abandoned work. Remedy: continue native drain despite repeat cancellation,
then propagate it; or hold admission until a completion callback releases it.
Reproduction: `test_repeated_cancel_cannot_release_native_admission_early`.

## Actual results and verified guarantees

Independent review: **33 passed, 7 strict xfailed** (40 collected).
Review plus existing app suite: **104 passed, 7 strict xfailed in 3.45 s**.
Without the read-only polish variable on current main: **82 passed, 28 skipped,
1 strict xfailed in 3.06 s**; the skips are explicitly unmerged polish checks.
All seven with `--runxfail`: **7 failed, 33 deselected in 1.21 s**, on documented
behavioral assertions, not setup/prerequisite failures. Logs under
`D:\contextvoice-data\runs\review-app2`: `tests-rebased.txt`, `exact-findings.txt`.
These measure offline plumbing, not production accuracy/model latency.

- Native `_thread` callers run three fake GPU clips per device (`auto`, `cuda`):
  success/failure/recovery/close. App and actual ASR lifecycle nest real isolated
  FileLocks with 0.5-second bounds. Construction/load/inference/release/close
  share one model thread; another thread acquires afterward. No global GPU lane.
- Worker close drains two accepted jobs, rejects new work, closes on owner thread
  and never opens an idle session. Event-based PTT start/close and inference/close
  tests finish without deadlock.
- TestClient overlap: alpha running, beta transcription/gamma refresh both 409,
  health busy True. Later beta/alpha retain separate contexts; alpha hits cache;
  exactly two collections. Provider error is generic 500, next request 200.
- Cache collection time consumes TTL; exact expiry, stat-preserving edit expiry,
  linked-worktree common-ref invalidation, nested-field deep-copy isolation,
  invalid refresh eviction and LRU promotion pass.
- Polish hints OFF/enabled/unsupported match health/status; context still reaches
  fusion and is cached. HTTP queries cannot grant hints/cloud or change model.
  CLI defaults/flags match. Cloud decoder/resolver refuse before imports without
  opt-in; lazy custom stage lacking explicit model refuses dispatch. Explicit
  opt-in passes the exact configured model to a fake stage only.
- Four decoder paths (injected public, two public import paths, class) retain
  fused candidate order, boundaries, base transcript, punctuation, internal
  whitespace and phone evidence. No reconstruction from base ASR.
- Actual evaluator: identical audio/context with changed reference/target fields
  yields identical app inputs/hypothesis; only scoring changes (hits 1 then 0).
  References withheld; adapter accepts only audio/context and reports finite
  measured stage timings.
- Desktop plain/annotated/system-note controls deliver identical selected text
  to print/mocked paste. Note is explicit; plain+note rejected. Remote annotated
  JSON keeps alternatives, redirects disabled, non-loopback needs opt-in.

## Focus and measurement limitations

Foreground window plus native focused-control HWND is a coarse guard. It cannot
identify DOM composers, tabs/virtual controls sharing an HWND, or focus leaving
and returning between checks. Final focus check and Ctrl+V are not atomic.
Do not call this composer-bound delivery. Early unavailable/window/control/
modifier guards pass using fakes; no actual user's window, clipboard, keys or
microphone was accessed.

Real CTranslate2/ORT inference, GPU native failure cleanup, live mic/global
hotkeys, rich clipboard formats and OS timing remain unmeasured here. Prior CPU
pilot used explicit hints and is not evidence for the new default. No general
accuracy improvement claimed.

## Reproduce and lead handoff

Shared CUDA-complete venv; **new deps none, spend $0**, no installs/uv sync,
push/subagents/model work. Temp/logs/cache stay on D:. Missing dotenv path avoids
loading main keys. Socket guards deny ordinary networking and llm.chat is denied;
only Windows stdlib asyncio's internal socketpair wakeup connection is allowed.

```powershell
Set-Location C:\Users\senni\contextvoice-wt\review-app2
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_ENV = 'D:\contextvoice-data\runs\review-app2\absent.env'
$env:OPENROUTER_BUDGET_USD = '0'
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:TEMP = 'D:\contextvoice-data\runs\review-app2'
$env:TMP = $env:TEMP
$env:CONTEXTVOICE_REVIEW_POLISH_ROOT = 'C:\Users\senni\contextvoice-wt\app-polish'
& D:\contextvoice-data\venv\Scripts\python.exe -B -m pytest `
  tests/app_review tests/app -q -rx -p no:cacheprovider `
  --basetemp D:\contextvoice-data\runs\review-app2\pytest-review
```

Explicit polish variable imports its app files read-only under an isolated package
name; shared types/ASR/decoder/eval/fusion stay on this worker's PYTHONPATH. No
branch files copied/modified. Thus 111-case run covers merged app tests plus the
polish candidate against merged components; it does not claim polish is merged.

After lead merges polish, clean-rebase and remove `CONTEXTVOICE_REVIEW_POLISH_ROOT`
to test this checkout directly. Before merge, tests needing polish explicitly
skip when that variable is absent. After owner fixes, strict XPASS deliberately
fails: remove only resolved markers and rerun. Fixes belong to lead/app/fusion
owners; this review requests no shared-file edits/dependencies.
