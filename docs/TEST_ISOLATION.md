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

No new dependencies, hardware/model calls, inference, provider spend, installs,
or network requests are needed by the isolation tests.

### Full offline validation, 2026-10-12

Exactly one full required suite run, on isolation commit `97a5d7a` rebased onto
main `2bb0f48`: **1368 passed, 1 skipped in 98.57 seconds**. Command:
`python -m pytest -m 'not gpu and not network' --durations=10 --basetemp <unique D: run>/pytest`.
The larger count includes tests newly merged into main before this run.

Top ten call durations (seconds):

```text
21.50 data_controls/test_controls.py::test_full_fake_build_and_pair_scoring
 7.93 data_review/test_adversarial.py::test_read_only_inventory_when_local_public_data_available
 3.81 test_harness_isolation/test_lock_isolation.py::test_cold_pytest_import_order_markers_teardown_and_process_namespaces
 2.93 context_ablation/test_token_transport.py::test_audit_is_separate_reproducible_and_preserves_frozen_inputs
 2.76 app/test_pipeline.py::test_audio_is_resampled_to_contract
 2.36 eval_review/test_metrics_and_failures.py::test_empty_reference_insertion_uses_corpus_reference_denominator
 2.12 data_synth/test_synth.py::test_cpu_provider_is_explicit
 1.55 acoustic_review/test_hint_budget.py::test_actual_bpe_combined_budget_and_native_prefix[False-0]
 1.53 data_controls/test_controls.py::test_build_resume_strict_manifests_and_audio_hashes
 1.26 data_public/test_provenance.py::test_retrospective_dry_run_apply_and_backup_preserve_artifacts
```

Owned-file Ruff passed. Repository-wide `ruff check .` reported **30 existing
findings across 13 unowned files**. Every reported file's worktree blob matched
its main blob; no lint rules were changed or ignored. Those findings require
their owners' changes if a clean repository-wide Ruff run is required.

Full logs are under
`D:/contextvoice-data/runs/test-temp/test-lock-isolation-validation-2b10dbe8-b964-4114-8449-48e060c0f468/`
(`pytest.log`, `ruff.log`). The lower elapsed time is an observation, not a
controlled attribution to lock isolation: audit durations, caches, concurrent
workload, and the test set differ from the lead's earlier run. No actual
production mutex was deliberately acquired or held to simulate contention.
