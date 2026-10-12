# ASR + context integration review

Worker: `review-asr-context`, branch `w/review-asr-context`. Reviewed merged
ASR/context at `2ccdeac`. Only review tests and this report are changed.
Offline, synthetic inputs, no paid calls, no actual GPU, no new dependencies.

## Ranked actionable findings

1. **R1 / high: Windows junctions escape repository boundaries.**
   `collector._repo()` rejects `Path.is_symlink()`, but directory junctions
   report false and `os.walk(..., followlinks=False)` traverses them. A synthetic
   junction into a sibling directory leaks `OutsideReviewSentinel` into terms,
   summary, and ASR hints. Reject `is_junction()`/reparse directories and check
   resolved containment before reading. Apply the policy to the root and
   explicit file inputs as appropriate. `test_repo_rejects_directory_junction`
   creates and unlinks only its own temporary junction on D:.

2. **R2 / high: multiline credentials survive redaction.**
   `_clean()` drops only a line containing the assignment key. JSON with the
   value on the next line and YAML `password: |` preserve a synthetic secret as
   a term/snippet. Reject or structurally redact secret subtrees/continuation
   blocks before extraction; known token-prefix filtering is insufficient for
   arbitrary passwords. Tests assert a harmless neighbor survives as well.

3. **R3 / high: default `auto` breaks CPU/offline operation.**
   Whisper selects `compute_type="float16"` for `auto`, regardless of the
   eventual CPU device. Both engines import torch for `auto` even when the
   backend can operate on CPU without it. They also acquire the GPU lock and
   unload on every call for auto-CPU. Resolve the effective device lazily,
   choose compatible compute/provider settings, preload CUDA DLLs only for
   actual CUDA, and base locking/cache lifetime on the resolved device.
   Tests independently reproduce the torch requirement and float16 selection.
   Explicit `cpu` works and caches without touching the GPU lock.

4. **R4 / high: conversion errors can retain GPU backend past unlock.**
   A suspended Whisper segment generator retains its backend. If WordHyp
   conversion raises (e.g. invalid probability), `_call()` clears traceback
   frames but the currently executing `transcribe()` frame still owns the
   generator. `_release()` clears the engine field; actual backend destruction
   occurs after the guard exits. Close/delete the segment iterator in a
   `finally` inside the guard and clear backend-holding result locals before
   releasing it. Fake backend destructor proves lock depth is zero; no GPU is
   used. Existing direct backend-failure tests do not cover this path.

5. **R5 / medium: prose frequency crowds identifiers out of bounded hints.**
   Repeating `documentation` 50 times plus one `useState` with `max_terms=1`
   retains only `documentation`; `context_hints()` passes that through. Code
   comments also become identifiers because `code=True` classifies all tokens
   alike. Add source/structural identifier evidence, penalize ordinary prose,
   and reserve bounded hint capacity for project names. Treat the proposed
   retention rule as a product policy regression, not proof of measured WER.

6. **R6 / medium: generated/minified assets lack default exclusion.**
   Without a repo ignore rule, `bundle.min.js` and `api.generated.ts` supply
   repeated noise. Add configurable default generated patterns and/or generated
   headers, retaining an explicit opt-in for useful generated API identifiers.

## Tests and limits

`tests/integration_review/test_asr_context_review.py` contains strict xfails for
unfixed findings: an owner fix becomes XPASS and requires updating/removing the
marker. Run with `--runxfail` to see the desired-contract failures directly.

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\review-asr-context\src'
$env:PYTHONDONTWRITEBYTECODE='1'
New-Item -ItemType Directory -Force D:\contextvoice-data\runs\review-asr-context | Out-Null
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe -m pytest tests/asr tests/context tests/integration_review -q -rx -p no:cacheprovider --basetemp=D:\contextvoice-data\runs\review-asr-context\pytest-tmp
```

First run: 71 passed, 1 skipped (unprivileged Windows symlink creation),
9 expected failures, 1.04 s. Junction reproduction runs without symlink privilege.
One initial harness run had a missing D: parent directory; corrected before
recorded results. Test inputs contain synthetic sentinel strings only.

Context-only collection in a fresh interpreter imports no config, torch,
onnxruntime, faster-whisper, or LLM module. Explicit CPU transcription never
takes a GPU guard; close is idempotent. GPU-session nesting/generator consumption
and ordinary exception release pass existing fake-backend tests. Real VRAM,
CUDA initialization, ASR accuracy, and acoustic latency are not measured.

Parakeet confidence is `exp(mean(token logprobs))`, not calibrated correctness;
missing confidence uses contract sentinel 1.0. Ends are next-word onset/clip end,
so a word at 0.2 s can end at 20 s. These are documented adapter limitations,
not new faults. Shared contracts cannot express unknown confidence or inferred
alignment provenance; lead should ensure fusion consumers do not treat them as
certainty/measured acoustic intervals.

Collected forms include `h t t p client`, `a p i`, and
`auth provider dot t s x`; exact written names reach Whisper hints. Acoustic
matching is pending review against the newly merged phonetics implementation.
