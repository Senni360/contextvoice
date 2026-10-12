# Independent evaluation/data review, round two

Lead integration, 18:58 CEST: R2-N1 and R2-N2 are closed by paired scorer
commit `a44b95a`, merged in `40ed517`. Both independent reproductions now run
as ordinary regressions. Historical findings and dataset caveats below remain.

Reviewer branch: `w/review-eval-data2`, assigned worktree
`C:/Users/senni/contextvoice-wt/review-eval-data2`, 2026-10-12.
Read `docs/TEAM.md` and `docs/ARCHITECTURE.md` fully. Restored only the prior
reviewers' owned tests and documents, preserving the original directory/file
names. Production, shared contracts and dependency files were not edited.
Shared venv: `D:/contextvoice-data/venv/Scripts/python.exe`; own src imports.
Spend $0; no network, GPU, ASR, LLM or sub-agents; new dependencies none.
Rebased cleanly onto main `8c033e6`, including public hardening merge `a6f720b`.

## Eval closures with independent evidence

- **R1 closed:** the frozen/slotted request excludes reference, spoken form,
  targets, root and context path. Assignment fails. The old `request.text`
  oracle now yields three `AttributeError` pipeline failures and null quality.
  Valid metric fixtures use explicit scripted answers selected by ID. This
  prevents accidental reference-field leakage, not malicious filesystem access.
- **R2 closed:** forged target hits (999) and unknown status (`discarded`) are
  rejected with source/row context. Existing owner tests additionally exercise
  counts/ratios, booleans, timings, errors, status and CLI refusal before output.
  Complete context snapshots detect omitted FA. A deliberately truncated legacy
  FA list remains accepted **only with completeness-unverified classification**;
  this is the declared compatibility limit, not proof of complete TermFA.
- **R3 closed:** incompatible WER policies are refused; source measurement and
  provenance survive pooling; duplicate new run IDs and duplicate paths are
  rejected. Repeated-run pooling has overlap diagnostics. Separate cache/startup/
  configuration groups remain descriptive caller-classified wall timings.
- **R4 closed:** a declared context missing targets fails preparation without
  calling the pipeline. Null context is explicitly a no-context control;
  `strict` refuses targeted null context. Deliberate changed-context tests opt
  into labelled diagnostic mode and preserve missing-target counts.
- **R5 contract gap closed:** default execution/cache/startup states are unknown;
  audio/context hashes and source metadata survive. A changed context leaves the
  manifest hash equal but changes the context hash and FA snapshot. Declarations
  and hashes do not independently prove fresh inference or model startup.

The real baseline harness is exercised with fake stages: fresh and cached rows
remain accepted by validated aggregation; cache replay contributes no fresh E2E
or ASR stage sample, no model call repeats, historical Transcript latency is not
reused, failures retain stage/coverage, and legacy FA validation is labelled.

## Public-data closures with independent evidence

Public collision/strict-JSON hardening is closed in merged `a6f720b`. The three
original remaining strict xfails became **XPASS(strict)** before marker removal:
ContextASR ambiguous basenames, Hear source-path flattening, and duplicate JSON
keys. The context-membership xfail was already removed after eval-fix proof.
The final tests require a specific basename collision rejection with no published
or staging artifact, and require distinct Hear paths to build successfully with
two distinct exact PCM signals. No broad exception is accepted as success.
Additional preflight probes cover case-only basenames and a collision hidden
behind domain/limit selection, Hear slug collisions, case-only paths and
conflicting hashes. All reject before download/conversion/audio write, clean
staging, and publish no dataset. Existing public-owner tests cover Windows device/
ADS/traversal paths, archive duplicates/links, refusal to overwrite existing
artifacts, failed-build rollback and new source/output hashes.

## New unresolved companion findings

**R2-N1, P2 — fixture provenance is not enforced across the companion boundary.**
`scripts/benchmark_pairs_run.py:load_reports/build_report` inspects only a custom
per-row `measurement="SCRIPTED_TEST_ARTIFACT_NOT_ASR"` marker. A new generic
evaluation report declaring `provenance.execution_mode="scripted"` and
`measurement.benchmark_eligibility="fixture"` passes without `scripted=True`.
The output is labelled `scored_eval_outputs`, and the full execution provenance
is dropped. This does not itself assert ASR execution, but bypasses the scorer's
explicit fixture opt-in and loses the evidence needed to interpret it. Require
explicit scripted opt-in for these existing declarations and preserve report
and row execution/provenance in both eval and baseline adapters.

Trigger: `test_companion_requires_scripted_opt_in_for_hardened_fixture_report`.
The control test with `scripted=True` passes and computes lexical TermAcc 1.

**R2-N2, P2 — malformed failures are accepted as quality exclusions.**
`join_output` accepts an imported row with `status="error"`, `error=None`, and
leftover success hypothesis/metrics. The hardened generic aggregator rejects
that same row. The companion silently excludes it and reports an unknown-stage
failure. Validate structured failure/no scored metrics and the success/error
contract before scoring, while retaining legitimate baseline metadata.

Trigger: `test_companion_rejects_unstructured_scored_failure` first asserts
generic aggregation rejects the exact row, then requires companion refusal.
Both new regressions are **strict xfails**, not closed findings or test skips.
Keep them until the owners' actual fixes make their original assertions pass.

## Read-only artifact audit

Evidence: `D:/contextvoice-data/runs/review-eval-data2/inventory.json`.
All four public manifests were stable, test-only and hash-aligned; strict
manifest/context loading, reference/context target membership, sidecar ID and
duration alignment, finite non-silent PCM16/mono/16kHz audio checks pass. Cached
publisher metadata matches references and supplied histories. No implicit
HearInContext candidate/reference leakage was found. Counts:

| Dataset | Rows | Unique WAVs | Targets | Unique seconds |
| --- | ---: | ---: | ---: | ---: |
| LibriSpeech | 240 | 240 | 0 | 2148.47525 |
| AMI | 160 | 160 | 201 | 1084.1799375 |
| ContextASR | 120 | 120 | 888 | 5153.3866875 |
| HearInContext | 320 | 40 | 66 | 123.08 |
| Total | 840 | 560 | 1155 | 8509.121875 |

Source PCM compared independently for 240 LibriSpeech + 160 AMI + 40 Hear WAVs:
440 matches, zero mismatches. ContextASR source text/entities match all 120 rows;
**its 120 original WAVs and remote TAR are uncached and remain unverified**.
It remains a narrow BANK-family publisher-TTS/oracle subset. Retrospective
output hashes/runtime do not establish historical conversion versions.
License conclusions rely on retained local source cards/notices, not new web
checks; preserve CC BY 4.0 attribution, the ContextASR MIT dataset card and
HearInContext Apache-2.0/third-party notices. The ContextASR license link is now
pinned to its declared revision in local provenance.

Hear: 20 whole parent groups, 80 rows per C0/C1/U/C3, 40 shared waveforms;
14 parents have complete exact-C3 target coverage. Casefold branch/reference
membership is complete. AMI uppercase strict spelling and overlapping labels
still require the separate lexical companion. Whole-parent bootstrap and
case-sensitive/lexical arithmetic are covered by the owner companion suite;
**no actual ASR was run for either companion in this review**.

Frozen full coding corpus: 600 unique WAVs, 985 targets, 2936.9508125 seconds,
60 clips per repository, 150 per augmentation condition. Fingerprints, recipe
hashes, written/spoken mappings and split checks pass. Pilot: 30 clips/49 targets,
with all 30 reference texts shared with full; voice/augmentation confounding
remains in pilot. Human coding dictation accuracy remains unmeasured.

## Reproduction and validation

```powershell
$env:PYTHONPATH="$PWD\src;$PWD"
$env:PYTHONPYCACHEPREFIX='D:/contextvoice-data/cache/review-eval-data2-pycache'
$env:NUMBA_CACHE_DIR='D:/contextvoice-data/cache/review-eval-data2-numba'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:CUDA_VISIBLE_DEVICES=''
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python -m pytest tests/eval tests/eval_review tests/data_review tests/data_public tests/baselines tests/benchmark_pairs -q -rx --basetemp=D:/contextvoice-data/runs/review-eval-data2/pytest-final -o cache_dir=D:/contextvoice-data/cache/review-eval-data2-pytest --junitxml=D:/contextvoice-data/runs/review-eval-data2/pytest-final.xml
& $python tests/data_review/audit.py
& $python tests/eval_review/run_fixture.py
& $python -m ruff check tests/eval_review tests/data_review
git diff --check
```

The audit reads datasets and writes only review inventory; it never calls the
synthetic validator that writes into a dataset. All test fixtures/outputs are on D:.
An initial parallel check encountered transient `MemoryError` while reading
1MiB hash buffers; those affected tests passed in a sequential rerun. The cache
fixture now uses distinct content hashes to ensure each first-run row is fresh;
identical silent files correctly share baseline caches across IDs.

Final combined check on main `8c033e6`: **274 passed, 2 strict xfailed, 54 subtests
passed in 32.75 seconds**, no ordinary skips, unexpected failures or errors.
Only the two new companion findings remain xfailed; all nine original strict
xfails are now passing regressions (five eval, four data). Review directories
alone contain **85 passing cases and two strict xfails**. Ruff and
`git diff --check` pass. JUnit evidence is at the D: path shown above. No extra
dependency was installed and no production/shared-file edit is requested on this
branch; companion fixes belong to the lead/eval owner.

Final real-WAV silent/scripted check: ten runs each have 3/3 successes, zero
errors, TermAcc **2/3**, TermFA **1/3**, WER **1/8**, 0.75 seconds of loaded silence.
First-evaluate mean total wall time: **53.8263 ms/utterance**. Nine subsequent
runs / 27 utterances average **5.6993 ms/utterance**, total RTF **0.0227972**.
These include preparation/hash/scoring and concurrent machine load; the first
mean mixes a first utterance with later utterances, not independent cold starts.
No model construction/execution or speech accuracy is measured. The blocked
oracle has three pipeline failures and null quality; forged counts/statuses
are rejected. Full paths, summaries and rejection messages are in
`D:/contextvoice-data/runs/review-eval-data2/fixture-evidence.json`.
