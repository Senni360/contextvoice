# ASR + context integration review

## Round-2 update: original findings closed

Worker `review-asr-phones2` restored only the original `tests/integration_review/`
and this document from `w/review-asr-context`, then rebased onto main ASR merge
`9098a98`. All **22 original review cases now pass**, with all **11** former
strict xfails converted to ordinary regression tests after actual XPASS proof.
No production edit, new dependency, model inference, paid call or GPU job.
The history below records what was wrong at the original revision and does
not describe current blockers.

- Main's context hardening passes junction containment, JSON/YAML multiline
  sentinel redaction, identifier priority, generated-file default filtering,
  and source-first bounded traversal.
- Main's ASR repair passes CPU-only automatic device selection without torch,
  compatible Whisper compute type, and suspended-generator conversion-error
  backend destruction inside the GPU guard. The CPU-only test now explicitly
  mocks zero CTranslate2 CUDA devices, rather than relying on this CUDA host.
- Main's app forwards `auto`; the regression imports the merged own-worktree
  module with its correct package context, avoiding a stale sibling import.
- Existing native offline G2P/search still identifies **7/7** written terms.

Run with shared `D:\contextvoice-data\venv\Scripts\python.exe`,
`PYTHONPATH=C:\Users\senni\contextvoice-wt\review-asr-phones2\src`:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/integration_review -q -p no:cacheprovider --basetemp=D:\contextvoice-data\runs\review-asr-phones2\pytest-integration
& D:\contextvoice-data\venv\Scripts\python.exe tests/integration_review/measure_context.py
```

The original measurement runner was preserved, changing its output destination
to `D:\contextvoice-data\runs\review-asr-phones2\clone-measurements.json`.
New CPU-only collection measurements use the same three serial timing runs
per clone and a separate fourth tracemalloc run. Default collection budgets,
uncontrolled OS/disk caches and contention; no transcription accuracy claim.
Current median wall ms / Python allocation peak MiB:

- click **563.02 / 3.32**; express **254.01 / 1.61**.
- fastapi **1,040.16 / 5.36**; flask **491.79 / 3.51**.
- pydantic **2,035.56 / 9.66**; pytest **971.31 / 6.26**.
- requests **277.58 / 2.69**; rich **904.64 / 4.92**.
- vite **1,762.14 / 8.51**; zod **1,202.11 / 20.78**.

All clones return 500 retained terms. FastAPI now reads **252** documents
instead of exhausting the original 1,000-file cap with mostly docs. Vite
`defineConfig` ranks **3** instead of **65**; Zod `safeParse` ranks **2** instead
of **11**. Ranking improvements are directly observed, but the runs are not
paired controlled latency benchmarks. Identifier-shaped top-64 counts are
only a spelling proxy; the low Zod count does not mean its lowercase code
symbols are prose. Cold collection can still cost seconds; merged context
caching is therefore useful for interactive use.

New acoustic counterexamples, actual BPE-budget checks, saved-data validation,
and cold/warm timing limits are recorded in [REVIEW_ACOUSTIC2.md](REVIEW_ACOUSTIC2.md).

## Original review history (all R1–R8 now closed)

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

7. **R7 / high: unmerged app silently turns `auto` into CUDA.**
   Read-only review of sibling `app/src/contextvoice/app/pipeline.py` found
   `_LazyEngine._get()` sends no device argument for `auto`. Both ASR constructors
   default to CUDA, so default CLI/app operation never selects CPU automatically.
   Forward `device="auto"` and fix R3, or resolve device centrally. The offline
   regression imports the sibling file read-only, injects a CUDA-default
   constructor and observes CUDA; it skips if app source is unavailable.

8. **R8 / medium: bounded alphabetical traversal can omit package source.**
   FastAPI reaches 1,000 files with zero retained terms sourced from `fastapi/`;
   `APIRouter` is absent, and `FastAPI` ranks 387 via other documents. A synthetic
   two-file budget similarly reads `docs/` and never `src/`. Reserve budgets for
   source/current files; prioritize package roots over translated docs, assets,
   changelogs, and dependency metadata. Defaults remain bounded and deterministic.
   This priority rule, like R5/R6, is a recommended product policy.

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
9 expected failures, 1.04 s. After native G2P/app review: 78 passed, 1 skipped,
10 expected failures, 1.89 s. Final run after rebase onto main `56bc648`:
**78 passed, 1 skipped, 11 expected failures in 1.81 s**. All 11 failures
were also run without xfail masking and checked for the intended assertion or
missing-torch exception. Ruff check and format check pass.
Junction reproduction runs without symlink privilege.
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
`auth provider dot t s x`; exact written names reach Whisper hints. After
rebasing own committed work onto main, real bundled G2P + PhoneLexicon ranked
the correct term **7/7** against competitors. Four spelled forms plus XMLParser
had distance 0; `read me dot m d` to README.md had distance 0.250 and `sequel
client` to SQLClient 0.281. These are pronunciation-matching checks, not ASR
accuracy measurements. A README acronym spelling and natural "read me" differ;
collecting project-specific pronunciations remains useful.

Installed CTranslate2's CPU capability query returned float32/int16/int8/
int8_float32; float16 is unsupported on this machine. No CUDA query was made.

Read-only decoder inspection: NBestRescorer returns `no_alternatives` for stock
ASR because both engines honestly expose empty nbest. To exercise n-best
rescoring, wire decoder's CTranslate2NBestAdapter explicitly. Its CUDA path
caches the native model across calls and only unloads on `close()`, unlike
stock ASR's per-call release; do not assume ASR's GPU lifetime guarantee applies
to that adapter. No decoder model was loaded or paid/local LLM call made.
The current fusion source treats missing prob=1.0 conservatively and does not
replace it acoustically; inferred Parakeet end spans still require care.

## Ten-clone CPU measurements

All ten public clones under `D:\contextvoice-data\repos` were available; no
separate `collected10clones` directory was present. Reproduce with the same
PYTHONPATH/environment above and:

```powershell
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe tests/integration_review/measure_context.py
```

Three serial collection runs per repo; median wall milliseconds. Python
allocation peak is measured in a separate fourth run with tracemalloc, not
included in latency. Disk/OS caches are uncontrolled; these are development
machine observations, not a repeatable cold-storage benchmark. All runs use
default collection limits. JSON output:
`D:\contextvoice-data\runs\review-asr-context\clone-measurements.json`.

- click: 630.79 ms median, 12.70 MiB Python peak, 156 docs, 1,365,120 bytes.
- express: 383.17 ms, 5.43 MiB, 176 docs, 728,784 bytes.
- fastapi: 2,991.09 ms, 47.96 MiB, 1,000 docs, 7,405,972 bytes.
- flask: 555.37 ms, 12.25 MiB, 218 docs, 1,187,944 bytes.
- pydantic: 2,279.81 ms, 39.68 MiB, 557 docs, 6,786,593 bytes.
- pytest: 2,659.13 ms, 43.50 MiB, 680 docs, 5,679,341 bytes.
- requests: 352.80 ms, 8.94 MiB, 83 docs, 629,172 bytes.
- rich: 1,523.87 ms, 27.95 MiB, 515 docs, 3,976,087 bytes.
- vite: 2,468.97 ms, 38.39 MiB, 1,000 docs, 4,077,998 bytes.
- zod: 2,284.95 ms, 33.55 MiB, 628 docs, 4,599,670 bytes.

Each returned 500 terms after scoring 4,708–34,955 unique candidates. Only
5–19 of the top 64 had camelCase/underscore/acronym spelling (a spelling proxy,
not semantic identifier ground truth). Hotwords were 478–631 characters, so
the 1,500-character truncation is not the explanation for these rankings.
Express ranks Added/Fixed/Closes/deps highly; FastAPI ranks de/PR/com/Sie and
avatar URLs; rich ranks x1b/07/e-07/u200d. Pydantic retains useful BaseModel
and SchemaValidator alongside URLs. Zod ranks expect/inst/ctx/params above Zod.
Vite defineConfig ranks 65 (just outside default 64 hints), createServer is
absent; Zod safeParse ranks 11, ZodString is absent. These observations support
R5/R8 without claiming a measured downstream transcription impact.

For Windows interactive latency, reuse context keyed by repo changes rather
than recollecting per utterance (the current app collects inside transcribe).
Select weighted top-k before generating spoken forms for discarded candidates;
cap/prioritize evidence as well as returned terms. These are remedies to
benchmark separately, not implemented optimizations.
