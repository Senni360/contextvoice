# App safety fixes

Worker `w/app-safety`, 2026-10-12. Scope: application shutdown, aborted
clipboard delivery, and repeated HTTP request cancellation (review R1/R2/R4).
ASR hints stay off. Fusion policy R3 belongs to the fusion owner.

Shutdown publishes a threading event before acquiring the final-delivery lock.
Delivery checks that event during modifier waits and before clipboard/key effects;
the lock still serializes delivery with shutdown. Native inference is drained,
not forcibly interrupted. The model worker retains its existing owner thread,
per-call GPU lifetime, and accepted-work shutdown behavior.

Async worker calls absorb repeated cancellation while their native future runs,
then propagate cancellation after completion, including failed native jobs. This
keeps the HTTP admission gate and health busy state held through native work.

## Clipboard delivery

`app/clipboard.py` supplies a lazy Windows text clipboard transaction. Snapshot
and replacement share an `OpenClipboard` lock; the receipt records the previous
text (or an empty clipboard) and the post-write clipboard sequence number. Failed
focus/modifier checks, shutdown, or exceptions before completed key delivery
attempt rollback. Sequence comparison and restoration share another native lock,
so another writer's contents are never replaced during that rollback. Identical
text from another writer changes the sequence too. Clipboard changes also skip
key delivery even if foreground focus is unchanged. Successful delivery leaves
the transcript on the clipboard.

Existing rich/non-text formats, unreadable contents, busy clipboard, or unavailable
sequence tracking cause delivery to fail before mutation. Only ordinary text is
backed up; rich formats are deliberately refused rather than flattened. Temporary
owner windows and native allocations have bounded lifetimes. Native write failure
attempts restoration while the original clipboard lock remains held.

`ClipboardPaster` accepts an injected transactional `clipboard`, or `copy`, `read`,
`sequence`, and `restore` hooks. Atomic custom `restore(change)` is required for
native-strength concurrency guarantees. Text-only hooks check current text and,
when supplied, sequence before restoring; their check/write pair is not atomic.
A copy hook can return its own sequence token to detect a concurrent write before
it returns. An already-loaded injected `pyperclip.copy` is paired with its reader;
arbitrary copy-only legacy hooks never read the real clipboard and cannot roll back.

## Verification

Read-only independent review, with all strict expected failures executed normally:
**40 passed in 1.36 s** (`--runxfail`). All seven original reproductions now pass:
R1 (one), R2 (three), R4 (one), plus R3's two fusion cases after the owner's merge.
App suite: **131 passed in 5.69 s**, including **26 new safety cases**. Separate
26-case run: **0.11 s**. Ruff lint passed for all app source/tests; format checks
passed for changed Python files. These results were measured on main `3d74c5a`
plus the safety commits before the final rebase. No review tests were changed.
After the final clean rebase onto main `dba66ca`, the combined review/app run
passed **171 tests in 3.82 s**, again with `--runxfail`; Ruff lint and changed-file
format checks passed. Log: `tests-rebased-final.txt` in the same run directory.

Regression coverage includes focus/window/modifier/shutdown aborts; concurrent
clipboard writes with different and identical text; an external writer waiting
through atomic restoration; rich/read-failure/busy refusal; empty/Unicode backup;
copy and key failures; shutdown without releasing held modifiers; and **20 repeat
cancellations** for both successful and failed native jobs. Review tests retain
native caller/FileLock, HTTP admission, context isolation and model owner-thread
shutdown checks.

Reproduce using the shared interpreter and this worktree's source:

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\app-safety\src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_ENV = 'D:\contextvoice-data\runs\app-safety\absent.env'
$env:OPENROUTER_BUDGET_USD = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:TEMP = 'D:\contextvoice-data\runs\app-safety'
$env:TMP = $env:TEMP
$env:CONTEXTVOICE_REVIEW_POLISH_ROOT = ''
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $python -B -m pytest C:\Users\senni\contextvoice-wt\review-app2\tests\app_review `
  -q --runxfail -p no:cacheprovider --basetemp D:\contextvoice-data\runs\app-safety\pytest-review
& $python -B -m pytest tests/app -q -p no:cacheprovider `
  --basetemp D:\contextvoice-data\runs\app-safety\pytest-app
& $python -B -m ruff check --no-cache src/contextvoice/app tests/app
```

Logs: `D:\contextvoice-data\runs\app-safety\tests-review-final.txt` and
`tests-app-final.txt`. All temp/log/cache output stays on D:. New dependencies and
shared-file requests: **none**. Spend: **$0**; no installs, sync, push, subagents,
models, GPU work, or shared environment changes.

## Limits

Offline injected services only. Real Windows clipboard/key/microphone behavior,
model accuracy and model latency were not measured. Native clipboard can become
busy during rollback; failure skips restoration and does not retry later against
potentially new contents. Focus plus modifiers plus sequence checking is still
not atomic with Ctrl+V, and HWND guards cannot identify a DOM composer. Shutdown
checks are cooperative; they cannot retract an OS key effect already begun.
Rich/non-text clipboard delivery needs a separate full-format snapshot backend
before it can be supported safely.
