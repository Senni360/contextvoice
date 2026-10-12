# Mechanical lint cleanup

Inspected the complete `64fbba9` tree on `w/final-lint` with the existing project
configuration and shared Python 3.12 environment, using Ruff 0.17.0. Full Ruff
reported **30 findings before cleanup and 12 afterward**. The remaining findings
are listed below; full-tree lint is **not clean**. No rules, configuration,
algorithms, numerical policies, or frozen fingerprinted sources were changed.

Final root check, 21:31 CEST: full-tree Ruff reports 13 findings. The 12 retained
findings below remain, plus an unused pytest import in the privacy regression
after its verified xfail decorator was removed. No production behavior is
affected; no source cleanup was made after the 21:20 build cutoff. Scoped checks
and the final 2,022-test run passed. Evidence: final-runtime/ruff-final.json.

## Changes

- Sorted imports in `src/contextvoice/data/synth.py`,
  `scripts/resolve_controls_audit.py`, and existing synthetic/resolver tests.
- Removed unused `Path` and `json` test imports and renamed the unused subprocess
  output in the crash test to `_out`.
- Used an equivalent single `with` statement in the existing lock-release test,
  and the equivalent package import in the mocked synthetic LLM test.
- Made `check=False` explicit in `scripts/data_synth_run.py` and the invalid-cap
  subprocess test, retaining their existing return-code handling.
- Parenthesized the existing concatenated prompt string in
  `scripts/resolve_compare.py` and replaced a test's literal string join with
  byte-equivalent adjacent strings.

No tests or dependencies were added. No models, GPU execution, network access,
or paid calls were used; spend was **$0**. The GPU-lock test exercises file-lock
exclusion with subprocesses, without accessing GPU hardware.

## Remaining findings

Locations below are from the final complete Ruff run.

| File | Lines | Rules | Reason retained |
| --- | --- | --- | --- |
| `scripts/resolve_compare.py` | 127 | B023 | Binding the loop closure changes capture behavior; requires owner review. |
| `scripts/resolve_compare.py` | 145, 179 | BLE001 | Narrowing exception catches changes experiment failure handling. |
| `scripts/resolve_controls.py` | 3, 102, 174 | I001, UP017 (2) | The runner is fingerprinted in the resolver controls freeze. |
| `src/contextvoice/llm.py` | 182 | TRY004 | Shared, fingerprinted source; changing exception type changes the contract. |
| `src/contextvoice/resolve/__init__.py` | 3, 5 | I001, RUF022 | Fingerprinted resolver source; preserve import/export bytes. |
| `src/contextvoice/resolve/controls.py` | 7, 69, 72 | I001, TRY004 (2) | Fingerprinted resolver source; exception changes also require behavioral review. |

Six remaining findings have Ruff safe fixes, but applying them would edit frozen
sources. No suppressions or exclusions were added to hide these findings.

## Validation

Run from this worktree in PowerShell with the shared environment:

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $python -m pytest tests/core_review tests/data_synth tests/resolve -m 'not gpu and not network' -q
& $python -m ruff check . --output-format concise
git diff --check
```

- Existing affected offline suites: **112 passed in 8.55 seconds**.
- Full Ruff: **12 documented findings**, exit status 1.
- Ruff on the eight completely cleaned files: **all checks passed**. The ninth
  changed Python file, `scripts/resolve_compare.py`, retains its three findings.
- `git diff --check`: passed.
- SHA-256 verification: **223 untouched tracked Python files** exactly match
  `git cat-file --filters 64fbba9:<path>` bytes, preserving the original checkout
  line endings. This includes all existing fusion/decoder code and all frozen
  research sources outside the explicit mechanical fix list.
- `src/contextvoice/fusion_acoustic*` does not exist at this base; no other
  worker's new files were introduced or edited.

The resolver freeze at
`D:/contextvoice-data/runs/resolver-controls/v3/freeze.json` references six Python
sources. Four current byte hashes match it. Two already differ at `64fbba9`
because the checkout uses CRLF while those saved fingerprints used LF:
`scripts/resolve_controls.py` and `src/contextvoice/resolve/controls.py`. Their
LF-normalized bytes match the recorded fingerprints, and their current raw bytes
exactly match the original checkout. They were left untouched; a raw-hash replay
from this checkout may therefore reject the preexisting line-ending mismatch.
Do not regenerate the freeze to make lint pass.
