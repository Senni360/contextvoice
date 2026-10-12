# Offline test lock isolation

Tests selected with `-m 'not gpu and not network'` must not reserve production
hardware or financial mutexes just because their model/provider calls are fake.
Locking itself remains part of the contracts under test.

## Evidence and scope

On 2026-10-12, a fail-before-acquisition probe of the existing
`tests/resolve/test_compare.py::test_runner_records_outputs_and_empty_probe_without_network`
failed at `scripts/resolve_compare.py:108 -> llm.spent_usd() -> _LEDGER_LOCK.acquire()`:
the lock path was `D:/contextvoice-data/locks/spend.lock`. That test already
redirects `LEDGER` and mocks chat, but leaves the mutex at its production path.
This can block behind a real paid call even though the test cannot spend money.
The probe never acquired the production lock or read the production ledger.

A synthetic mocked Pipeline with default `device="auto"` likewise attempted
`D:/contextvoice-data/locks/gpu.lock`; a guarded baseline failed before acquisition.
However, all **210 existing app/app_review tests passed** a production-acquisition
guard with isolation removed on current main (`239bae4`). GPU mutex contention
in those existing tests was **not reproduced**. The GPU isolation regression
protects the default-auto mock path without changing its public guard behavior.

The data-controls fake full build uses its own dataset `.controls.lock` and has
no `llm.spent_usd()`/ledger calls. The lead's 1324-test profile took 157.25 seconds,
with the fake full build at 39.57 seconds and the read-only inventory audit at
31.13 seconds. Neither measurement proves GPU or spend contention explains the
overall slowdown. Required data audits, hashing, checks, and production sources
are unchanged.

## Fixture behavior

`tests/conftest.py` installs an autouse function fixture for unmarked offline
tests. Each pytest process receives a randomly named session directory under
`D:/contextvoice-data/runs/test-temp/pytest-locks-<pid>-*`, and each test receives
its own `test-*` directory. The fixture redirects:

- `util._GPU_LOCK` to a real `filelock.FileLock` on `gpu.lock`;
- `llm._LEDGER_LOCK` to a real `FileLock` on `spend.lock`;
- `llm.LEDGER` and `llm.RUNS_DIR` to test-local spend/pricing storage.

The public `gpu_lock`, `spent_usd`, and `chat` functions are unchanged. No lock is
replaced by `nullcontext`, disabled, or forcibly released. Local worker guards,
engine instrumentation, and explicit core process/budget paths still override
the defaults during their normal fixture setup.

The fixture does not eagerly import any application module. A narrowly scoped
import finder patches util/llm immediately after a late normal import completes;
already-loaded modules are patched at setup. Local fixture teardown and worker
shutdown finish before original objects are restored. Temporary directories are
then removed. Engine owners remain responsible for releasing sessions and
joining worker threads; the harness does not conceal missing cleanup.

Tests with a `gpu` or `network` marker (including inherited markers) retain the
production GPU lock, ledger mutex, ledger, and pricing cache. Mark actual
integration tests accordingly. Arbitrary subprocesses do not inherit Python
module patches: pass an explicit temporary configuration/lock path, as existing
core process tests do. Independent processes running pytest each get their own
namespace. Directly constructed FileLocks at other paths are untouched.

## Verification

`tests/test_harness_isolation/test_lock_isolation.py` checks forbidden production
acquisitions/storage access, real nested/thread/process exclusion, release after
exceptions and process crashes, backend destruction under the default guard,
retained-session worker shutdown, and fresh namespaces per test/process.
Fresh subprocess pytest runs also check cold import laziness, local fixture
finalization, guard override preservation, marked-test production restoration,
and directory cleanup. Their marked tests only inspect paths; they never
acquire production locks or run integration jobs.

Scoped verification passed: **122 tests in 19.87 seconds**, covering new
regressions, resolver comparison, core budgets/processes, doctor, and independent
application residency checks. An earlier GPU-only scoped check passed **139 tests
in 22.17 seconds**, including lazy import and reference-blind contracts.

Run from the worktree with the shared venv and the worktree's source path:

```powershell
$env:PYTHONPATH = (Join-Path (Get-Location) 'src')
$env:PYTHONDONTWRITEBYTECODE = '1'
$validation = Join-Path 'D:/contextvoice-data/runs/test-temp' ([guid]::NewGuid().ToString())
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest -m 'not gpu and not network' --durations=10 --basetemp $validation
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check tests/conftest.py tests/test_harness_isolation
```

Full suite results and duration profile are recorded below after validation.
No new dependencies, hardware/model calls, inference, provider spend, installs,
or network requests are needed by the isolation tests.
