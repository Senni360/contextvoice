# Independent application review, round 3

2026-10-12; worker `w/review-app3`. Read `docs/TEAM.md` and
`docs/ARCHITECTURE.md` fully. Initial main/base: `95f401c`; clean rebase
onto main `ecf597a` before verification and `0283414` before handoff.
The latter adds unrelated runtime/noise work; source, app tests, pyproject and
team/architecture rules are unchanged from the verified base (checked by git diff).
Changes are restricted to `tests/app_review/`, `docs/REVIEW_APP2.md`, and
this report. Source and other workers' checkouts remain read-only.

## Original brief and review continuity

Independently audit Windows push-to-talk; clipboard, focus and modifiers;
shutdown and model-thread ownership; HTTP admission/cache concurrency;
cloud, remote and paste opt-ins; and Rich decoder routing. Use offline
fakes only: no real GPU/models/microphone/OS clipboard/paste, installs,
secrets, network, LLM calls, subagents, or main pushes. Spend cap: $0.

Round 2 (`w/review-app2`, report restored verbatim) collected 40 cases:
33 passed and seven strict xfails. Findings: R1 shutdown during modifier
wait still pastes (P1); R2 aborted copy overwrites previous clipboard (P2);
R3 advertised conservative fallback rewrites `use state`/`click house` (P1);
R4 repeated async cancellation releases admission during native work (P2).

Owner response: `w/app-safety`, commits `72ca124`, `97c0b69`, `95a51a2`:
thread-safe shutdown event, sequence-based clipboard ownership with conditional
restore, and repeated cancellation drain. Owner reported 171 passing cases,
including all 40 independent cases with `--runxfail`. Guarded fusion and
app polish are on main; safety merge is `ffb2aff`. Lead supplied a 926-pass
merged-suite result; that number is prior evidence, not this review's measurement.

## Verified closure of prior findings

Before editing any marker, all original 40 cases passed against this checkout
with `--runxfail` in 1.60 s. Evidence:
`D:/contextvoice-data/runs/review-app3/prior-runxfail.txt`.
Only the four decorators covering seven proven failures were removed.
R1-R4 are closed on this merged snapshot. Historical round-2 text is preserved.

## Ranked outcome and remaining objections

No open P1/P2 finding reproduced in the merged application or the committed
warm-model candidate. The prior ranking remains historical: R1/R3 (P1),
R2/R4 (P2), all closed by the seven unchanged behavioral assertions.
No source changes are requested by this round.

Optional warm-model implementation `4209e20`, now branch tip `5f53509` with
documentation-only follow-up, was reviewed read-only after commitment. It is
**not merged into the main snapshot reviewed here**. All candidate checks use
`CONTEXTVOICE_REVIEW_APP_ROOT` and load app files under an isolated package;
shared types, ASR lifecycle, decoder/evaluator and utility contracts still use
this review worktree's PYTHONPATH. Existing worker/HTTP checks now select the
same candidate fixture as policy/delivery checks; cache source is unchanged.
No application source was copied into this branch or another worker modified.

Seventeen added independent cases prove with fake native models and real,
temporary FileLocks:

- `auto`/`cuda`, warm off/on: lazy construction; invalid audio and context
  preparation do not load; two default GPU calls load/release twice with no
  idle lock retention. Opt-in calls load once and exclusively retain the lock.
- Construction, session entry/exit, inference, release and owned closure occur
  on one model thread. Weak references are dead after cleanup, and model
  destructors observe the lock held. A separate thread probes availability.
- Load, inference and resolver failure clear native references even while the
  failed Future remains alive; another job recovers. Owned close failure still
  exits the session, releases the lock and permanently stops admission.
- Concurrent closers wait for two accepted jobs; new work is rejected. Direct
  synchronous Pipeline calls retain their per-clip behavior even with the option.
- HTTP queries cannot toggle server residency or grant cloud/hints. Health and
  context refresh stay lazy. Injected pipeline shutdown exits the worker-owned
  session without closing caller-owned resources.
- For success and native failure, 24 repeated HTTP cancellations retain admission
  through blocked inference and blocked destructor cleanup; refresh receives 409.
  Cancellation propagates only after cleanup. Separate success/failure cases
  combine repeated cancellation with concurrent shutdown and prove no lock leak.

Remaining objections/limits: the candidate still requires lead integration;
production performance and hardware/OS behavior remain unmeasured. Candidate
docs correctly distinguish prior retained-session diagnostics from actual
product-path validation. No diagnostic numbers were remeasured here.

## Final measured checks

- Merged checkout: `tests/app_review tests/app` — **171 passed, 17 skipped in
  3.96 s**. All skips explicitly require the unmerged warm candidate; zero
  xfails remain. Log: `tests-rebased.txt`.
- Read-only candidate: `tests/app_review` — **57 passed in 2.64 s**, zero skips,
  xfails or failures. Log: `candidate-rebased.txt`.
- Scoped Ruff lint and formatting: pass; six Python files formatted. Logs:
  `ruff-check.txt`, `ruff-format.txt`. `git diff --check` passes.

Logs are under `D:/contextvoice-data/runs/review-app3/`. These timings measure
offline test execution, not transcription latency or model accuracy.

## Reproduce

```powershell
Set-Location C:/Users/senni/contextvoice-wt/review-app3
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_ENV = 'D:/contextvoice-data/runs/review-app3/absent.env'
$env:OPENROUTER_BUDGET_USD = '0'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$env:TEMP = 'D:/contextvoice-data/runs/review-app3'
$env:TMP = $env:TEMP
Remove-Item Env:CONTEXTVOICE_REVIEW_APP_ROOT -ErrorAction SilentlyContinue
Remove-Item Env:CONTEXTVOICE_REVIEW_POLISH_ROOT -ErrorAction SilentlyContinue
$reviewPython = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $reviewPython -B -m pytest tests/app_review tests/app -q -ra -p no:cacheprovider `
  --basetemp D:/contextvoice-data/runs/review-app3/pytest-repeat-main
$env:CONTEXTVOICE_REVIEW_APP_ROOT = 'C:/Users/senni/contextvoice-wt/model-residency'
& $reviewPython -B -m pytest tests/app_review -q -ra -p no:cacheprovider `
  --basetemp D:/contextvoice-data/runs/review-app3/pytest-repeat-candidate
& $reviewPython -B -m ruff check --no-cache tests/app_review
& $reviewPython -B -m ruff format --check --no-cache tests/app_review
```

After lead merges residency, omit the candidate variable and all 57 independent
cases should run against this checkout. Strict failure markers are removed only
after direct behavioral proof. The round-2 report remains byte-for-byte restored.

## Safety and measurement limits

Foreground/focused HWND is a coarse guard: DOM composers/tabs sharing HWNDs,
focus leaving and returning between samples, and final check-to-key races remain
outside its guarantee. Actual hardware, OS timing and model quality/latency
are unmeasured. Rollback can fail if the clipboard is busy, and copy/read-only
hooks cannot supply atomic native rollback guarantees; those are documented
limits, not newly reproduced regressions. Rich/non-text native clipboard
delivery is refused rather than flattened.

Independent tests deny ordinary socket connections and `llm.chat`; Windows
stdlib asyncio's internal socketpair wakeup is the sole connection exception.
Missing dotenv path avoids main secrets. All temp/log/cache output stays on D:.
No real GPU/models/mic/OS clipboard/paste, downloads, installations, secrets,
external network, LLM calls, subagents, main writes or pushes. New dependencies:
none; shared-file changes: none; spend: $0.
