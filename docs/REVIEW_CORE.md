# Shared-contract review

Reviewed main commit `da50a07` on `w/review-core`, 2026-10-12. Scope:
`types.py`, `config.py`, `util.py`, `llm.py`. Shared implementation and
`tests/core` were not edited. Added offline regression checks only under
`tests/core_review/`. No dependencies installed, no GPU work, $0 actual spend.
All test caches, ledgers and process output are under D:.

## Findings requiring lead changes

### R1 — P1: a nonfinite configured cap disables the global spend limit

Location: `config.py`, final `OPENROUTER_BUDGET_USD` assignment; `llm.py`,
the global comparison inside `chat()`.

Exact trigger: set `OPENROUTER_BUDGET_USD=nan` (or `inf` / an overflowing
numeric string). `float()` accepts the value without validation. With NaN,
`spent + reserve > budget` is always false. Two mocked requests costing
$0.06 each both dispatch and settle to $0.12. This continues without a finite
global limit unless every caller supplies a finite tag cap. `budget_usd` is
validated, but the configured shared cap is not. Both NaN and Infinity import
successfully in fresh Windows processes.

Remedy: validate the configured cap with `math.isfinite(value)` and `value >= 0`
when loading config; fail before paid dispatch on invalid configuration. Keep
zero as a valid cap. A defensive check in `chat()` is useful if the module
constant can be changed after import.

Reproductions: `test_nonfinite_global_budget_rejected_at_import` (two cases),
`test_nan_cap_must_not_dispatch_paid_work`. These are strict expected failures.

### R2 — P1: failed generation can be returned as a successful partial command

Location: `llm.py`, response processing and extraction of
`data["choices"][0]["message"]` in `chat()`.

Exact trigger: HTTP 200 with a choice containing `message.content="delete"`,
`finish_reason="error"`, and a provider error. The client settles reported cost
and returns `ChatResult(text="delete")` successfully. A resolver or decoder
therefore receives truncated output without a failure signal. This can change
the meaning of the user's command. The documented non-streaming protocol can
return errors alongside partial content in a successful HTTP envelope.
See the [OpenRouter error documentation](https://github.com/OpenRouterTeam/docs/blob/main/api_reference/errors-and-debugging.mdx),
sections “Non-streaming requests” and “Chat Completions”.

Remedy: recognize top-level errors, choice-level errors and an error finish
reason; preserve actual reported cost or the unresolved reservation, then raise
a clear provider exception. Do not silently promote partial content to success
or automatically retry ambiguously billed work. A body containing only `error`
currently retains the reservation but raises an unhelpful `KeyError`.

Reproduction: `test_error_finish_reason_must_not_return_partial_transcript`, a
strict expected failure. The fixture includes $0.03 reported usage so fixing
error signaling must preserve that accounting.

### R3 — P2: short channel-first chunks silently lose their sample count

Location: `types.py`, `as_mono16k()` channel-axis heuristic.

Exact trigger: int16 stereo `(2, 8)` input filled with 16384 at 16 kHz. The
function averages axis 1 and returns two samples at 0.5, instead of eight.
The current condition recognizes channel-first only when the second dimension
is greater than eight. Both small dimensions are inherently ambiguous; guessing
silently changes duration. Ordinary `(2, 20)` and `(20, 2)` PCM normalize
correctly.

Remedy: document and enforce samples-first as the canonical input layout, with
an explicit channel axis for channel-first callers; reject ambiguous shapes
unless an axis is supplied. Update callers/tests together if adding that argument.
Reproduction: `test_short_channel_first_pcm_preserves_sample_count`, a strict
expected failure.

## Verified guarantees and operational limits

- Four actual Windows subprocesses share one ledger and lock: one accepts a
  $0.06 mocked call against a $0.10 cap, three refuse before dispatch, total
  $0.06. This supplements the existing thread-concurrency test.
- Abrupt process exit during mocked dispatch (`os._exit(73)`) leaves the
  pre-dispatch $0.06 reservation durable; a fresh process acquires the released
  OS lock and refuses another $0.06 call. Reservation visibility is checked
  inside the mock before the simulated crash.
- HTTP 500/502/503/504 retain reservations and block another request. Invalid
  reported cost, malformed success data and a partially written ledger also
  retain spend or fail closed. The existing transport-timeout check passes.
- The GPU lock excludes another Windows process and releases after an exception.
- Fresh cached public pricing avoids HTTP. Expired nonempty or syntactically
  corrupt cache refreshes through mocked GET; unknown and dynamic model IDs
  refuse pricing. Normal signed/unsigned PCM extrema, silence, either ordinary
  channel layout, and contiguous float32 output pass without mutating input.
- Config and cache locations are absolute Windows D: paths in the isolated
  environment. `setdefault` deliberately preserves existing cache environment
  variables; launchers must set those to D: when that storage policy is required.

Reservations are conservative, not reconciled automatically. After a crash or
uncertain response, permanently retained reservations can exhaust the budget.
Keep this fail-closed behavior until a lead-owned reconciliation mechanism can
confirm charges. All paid calls and uncached pricing lookup hold the same lock,
so other workers wait through slow calls. This is safe for accounting but a
latency limitation. Tests did not exercise a real API, real resampling (librosa),
power loss, or live model downloads. A successful mock does not prove the remote
provider honors every price/token bound. No confirmed paid HTTP-408 undercount
is claimed: a timeout status alone does not establish that a request was billed.

## Reproduce

Run from `C:\Users\senni\contextvoice-wt\review-core` in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_DATA = 'D:\contextvoice-data\runs\review-core\config'
$env:CONTEXTVOICE_ENV = 'D:\contextvoice-data\runs\review-core\absent.env'
$env:OPENROUTER_BUDGET_USD = '0'
$env:HF_HOME = 'D:\contextvoice-data\hf_cache'
$env:TORCH_HOME = 'D:\contextvoice-data\torch_cache'
$env:XDG_CACHE_HOME = 'D:\contextvoice-data\cache'
$env:NUMBA_CACHE_DIR = 'D:\contextvoice-data\numba_cache'
$env:TEMP = 'D:\contextvoice-data\runs\review-core'
$env:TMP = $env:TEMP
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe -B -m pytest `
  tests/core_review tests/core `
  --basetemp D:\contextvoice-data\runs\review-core\pytest-tmp `
  -o cache_dir=D:\contextvoice-data\runs\review-core\pytest-cache -q -rx
```

Measured result: **39 passed, 5 xfailed in 5.60 seconds**. The five strict xfails
cover three findings; they prevent known bugs from being presented as passing
guarantees. Use `--runxfail` to inspect the failing assertions. Once the lead
fixes a finding, remove its marker (strict XPASS intentionally fails the suite).
Review fixtures deny unmocked `httpx.get/post`, use synthetic keys and isolated
ledgers, and subprocesses replace HTTP before attempting any chat.
# Lead resolution

All three findings were addressed after this review: finite/nonnegative caps are
validated at configuration and paid dispatch; partial provider errors raise after
their cost is recorded; short channel-first audio accepts explicit `channel_axis=0`.
The regression tests below now run as ordinary passing tests, with no xfail markers.

