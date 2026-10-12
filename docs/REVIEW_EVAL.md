# Evaluation review: benchmark integrity

**Round-one record:** findings and numbers below describe the original review,
not the hardened implementation. The original test paths are now integrated in
`w/review-eval-data2`, with safe scripted answers and corrected contract assertions.
For closure evidence, new findings, current commands and limitations, read
[REVIEW_EVAL_DATA2.md](REVIEW_EVAL_DATA2.md). R1, R2, R3, R4 and the generic provenance
gap in R5 are fixed by `7dbae99`; legacy TermFA completeness and independent model
execution/startup proof remain explicitly unverified. The old perfect reference
oracle now produces three pipeline failures, not perfect quality.

Reviewed on 2026-10-12 in `w/review-eval`, initially at
`22df4c572144bf19bed58bfc17af33b21f2c9e82`. Read `TEAM.md`, `ARCHITECTURE.md`,
and `EVALUATION.md` in full. Scope: `contextvoice.eval` metrics, manifests,
contexts, runner, report writer, and report aggregation. Only
`tests/eval_review/` and this document were changed. No production API changes,
new dependencies, GPU work, downloads, paid calls, or shared-venv changes.

The arithmetic for valid runner-produced rows agrees with the documented metric
definitions. **Do not use a passing fixture run as evidence of model quality.**
The supported utterance callable can copy its reference, and imported report
aggregation lacks row validation. These are the highest-priority findings.

## Ranked findings and exact requested fixes

### R1 — P1: the file adapter contract hands scoring truth to inference

Location: `src/contextvoice/eval/runner.py:248`; reference-bearing fields in
`src/contextvoice/eval/manifest.py:111` (`Utterance`).

`input_mode="utterance"` passes the full `Utterance`, including `text`, `spoken`,
and `target_terms`, to the pipeline. `lambda utterance, ctx: utterance.text`
achieves **TermAcc 1.0, WER 0.0, TermFA 0.0, coverage 1.0**, on **three silent
WAVs totaling 0.75 s**, without recognizing any audio. Its quality label is the
same `scored_successful_utterances_only` label as an ordinary run; input mode is
recorded, but reference exposure is not prominently identified. This is an
explicit supported mode, not evidence that an existing real adapter cheated.

**Fix:** replace the argument in file mode with an immutable `PipelineInput`
containing only `id`, `audio_path`, and independently sourced context information;
keep references, spoken references, targets, speaker/source/split labels, and
manifest-root access inside the evaluator. Retain the old behavior only as an
explicit reference-aware test mode, prominently label its output ineligible for
quality benchmarks, and require a dedicated opt-in. Migrate the scripted fixture
to the safe request: it only needs `id`. Default audio mode already passes an
array without scoring fields. A safe contract prevents accidental leakage; it
cannot sandbox a malicious Python callable or prove context was independently
constructed.

Evidence: `test_utterance_reference_oracle_obtains_perfect_silent_scores`, strict
xfail `test_file_adapter_contract_withholds_reference`, and the real-WAV oracle
report linked in the D: evidence JSON.

### R2 — P1: aggregation accepts impossible counts and unknown-status exclusions

Locations: `src/contextvoice/eval/report.py:132` and
`src/contextvoice/eval/runner.py:92`, `runner.py:146`.

`aggregate_reports` validates the outer kind/version/list, then trusts row counts
and statuses. Changing one two-target row's `target_hits` to **999** is accepted
and produces pooled **TermAcc 333.3333**, with three successful targets. A row
with `status="discarded"` is omitted from quality: summary says **3 attempted,
2 succeeded, 1 failed**, but `failures_by_stage` is **{}** and that row has no
error. Normal runner exceptions are preserved correctly; this defect is at the
imported-report boundary, including manually edited or corrupted shard reports.

**Fix:** validate every imported row before pooling: status must be exactly
`ok`/`error`; success requires a string hypothesis, consistent metrics, and no
error; failure requires a structured error and no scored metrics. Reject booleans,
nonfinite/negative timings and durations, malformed target lists, and invalid
count types/ranges. Require `0 <= target_hits <= target_count`, target count equal
to distinct target names, and reference word/error counts consistent with
`score_text`. Recompute reference/hypothesis-derived counts rather than trusting
them. Persist the scoring context-term snapshot if TermFA must be independently
recomputed; currently that snapshot is missing. Report malformed input with
source path and row ID, and make the CLI return code 2 before producing a pooled
report. Validate the same row contract in public `aggregate_results` or share one
validator. Do not silently convert malformed imported rows into exclusions.

Evidence: strict xfails `test_aggregate_rejects_forged_counts` and
`test_aggregate_rejects_unknown_status`; numerical reproductions in
`fixture-evidence.json`.

### R3 — P2: incompatible measurement policies can be pooled and lost

Location: `src/contextvoice/eval/report.py:145`, `report.py:160`.

Two version-1 reports declaring different WER normalizations are accepted.
Aggregation retains source paths/names/manifest hashes, but drops each source's
measurement policy, including term boundaries and input mode. The resulting
aggregate contains only generic quality/stage labels. Count pooling cannot make
incompatible counts comparable. Dropping input mode also hides whether a source
used the reference-bearing contract from R1.

**Fix:** preserve source measurement metadata and require matching WER
normalization, term-boundary policy, failure policy, and benchmark eligibility.
Reject incompatible quality policies before pooling. Separate latency summaries
by model/pipeline/configuration, cache mode, and startup mode; use distinct reports
for model/ablation comparisons. Add an explicit repeated-run/disjoint-shard policy
and show overlap counts. Repeated-run pooling is currently documented and therefore
not itself a defect; copied reports under different paths do double sample counts
without proving the samples are independent.

Evidence: strict xfail `test_aggregate_rejects_incompatible_wer_policies`,
`test_aggregate_source_provenance_loses_measurement_policy`, and
`test_duplicate_path_guard_does_not_detect_copied_run`.

### R4 — P2: context-derived target semantics are not validated or labelled

Locations: `src/contextvoice/eval/manifest.py:191` and
`src/contextvoice/eval/runner.py:227`.

Manifest targets must match the reference, but need not occur in the supplied
context. Replacing a declared context's terms with an empty list, or using null
context with targets, still permits TermAcc 1.0. This supports legitimate
no-context/wrong-context controls, but an ordinary context-restoration benchmark
can silently measure a different task from the architecture's definition:
targets are written reference terms originating from context.

**Fix:** add an explicit dataset/benchmark validation policy. For ordinary
context-consistent evaluations, require each target in the loaded context's
exact term set before inference. For controls, preserve target origin/context
identity separately, allow missing/wrong inference context deliberately, and
label the condition. Do not unconditionally reject useful controls. Include
counts of targets absent from supplied context in reports. The strict xfail
records the desired invariant for the ordinary declared-context condition;
this is a semantic validation gap, not a violation of the current documented
loader API.

Evidence: strict xfail `test_context_target_invariant_is_enforced` and
`test_absent_context_still_accepts_targets`.

### R5 — P2: generic reports do not establish fresh/cached or cold/warm provenance

Locations: `src/contextvoice/eval/runner.py:275` and
`src/contextvoice/eval/report.py:88`.

The runner honestly times callback wall duration; it cannot infer whether a
callback ran a model, returned a cache entry, or returned scripted text. Generic
reports omit pipeline/checkpoint/options/seed identity, cache state, startup
state, and audio/context content hashes. The same manifest hash can yield
**TermFA 1.0 or 0.0** after changing only a context file between runs. Replay
callbacks have identical measurement labels across first and later runs. This
does not make the wall clock wrong; it prevents interpreting that number as
real model or startup latency and reproducing the quality result from provenance.

**Fix:** allow caller-supplied benchmark provenance with explicit defaults of
unknown for cache/startup/model-execution state; persist audio/context hashes,
selected IDs, adapter identity, model/checkpoint/configuration, seed, code revision,
and environment versions. Store per-row cache/fresh-state evidence and separate
fresh E2E from cache-hit/mixed timings. Label first-in-process vs warm runs;
measure construction/startup separately if claiming startup latency. Caller
declarations alone are not proof of execution. Never infer fresh ASR time from
`Transcript.latency_ms` or historical cached stages.

Integration note: the newly merged `scripts/baselines_harness.py`/
`docs/BASELINES.md` describe safer stage boundaries, content-addressed caching,
and separate fresh/cached timing. This finding concerns **generic eval reports**;
it does not assert that those baseline reports lack their own provenance. The
baseline implementation was outside this focused review. Preserve its richer
metadata when introducing pooling rather than reducing it to generic eval fields.

Evidence: `test_context_changes_affect_scores_without_manifest_hash_change`,
`test_replay_and_fixture_callbacks_get_same_measurement_labels`, actual timings
below. No expected-failure test assumes the evaluator can automatically detect
an arbitrary callable's cache behavior.

## Metric and failure checks that passed

- TermAcc is exact and case-sensitive, uses Unicode word-character boundaries,
  and counts distinct names per utterance. Substrings, adjacent Unicode letters,
  digits, underscores, wrong case, and changed internal spacing do not count.
  Punctuation outside terms is a boundary; overlapping names count independently.
  Duplicates/repeated output do not inflate hits or false alarms.
- TermFA excludes exact terms already in the reference, counts one alarm per
  distinct name per utterance, and pools over successful utterances. It is
  case-sensitive: a case variant can be an alarm while normalized WER is zero.
- WER uses NFKC/lowercase/punctuation removal and pooled word-error counts divided
  by `max(1, sum(reference_words))`, not a macro average or a sum of per-row
  pseudo-denominators. It may exceed 1. In the unequal-reference adversarial case,
  micro WER is **4/6 = 0.6667**, macro WER **0.5**; micro TermAcc **1/3**, macro
  TermAcc **0.5**. Empty-reference insertions remain errors in mixed corpora.
- Prepare/pipeline/output failures remain rows. The targeted run reports
  **4 attempts, 1 success, 3 failures**, coverage **0.25**, successful TermAcc
  **1.0**, and attempted-target recall lower bound **2/5 = 0.4**. All-failed
  quality is null and attempted-target recall is zero. Normal failures remain
  visible after report pooling; Markdown explains successful-only quality.
- Unsafe/malformed rows cannot hide behind split/limit selection. Context
  validation happens before the callback. Pipeline context mutation cannot erase
  the original false-alarm vocabulary. Existing tests cover WAV/resampling,
  junction containment, interruption propagation, and mock GPU-lock boundaries.
- Unspecified stage times remain unmeasured, including nonzero shared
  `Transcript.latency_ms`. Wall totals include preparation/scoring and failures;
  reported parallel stage times are not added to wall totals. RTF pools duration,
  with each stage using only timed rows and exposing its coverage.

## Actual fixture measurement and limitations

`tests/eval_review/run_fixture.py` materialized the **existing main fixture** on
D:, read its real 16 kHz mono silent WAVs through `load_audio`, and used the
unchanged scripted outputs. No speech recording or new benchmark dataset was
created. Ten runs each had **3/3 successes, 0 failures**, **TermAcc 2/3 = 0.6667**,
**TermFA 1/3 = 0.3333**, **WER 1/8 = 0.1250**, and **0.75 s** loaded audio.

The first `evaluate` in a new Python process had mean total wall time
**71.42797 ms/utterance**, total RTF **0.285712**. Its first utterance took
**204.49700 ms** total, of which preparation took **204.08150 ms**. The next
**9 runs / 27 utterances** averaged **3.25359 ms/utterance**, duration-weighted
total RTF **0.0130143**. These timings include audio/context loading and scoring,
and can vary with imports, filesystem caching, and concurrent machine load. The
first-run mean mixes one initial utterance with two later utterances; it is not
three independent cold starts. No model construction happened in either group.

**Actual speech accuracy, ASR/phonetic/decoder/resolver model latency, GPU latency,
and application startup E2E are not measured.** These figures are only the
silent scripted runner check. Spend **$0**, model calls **0**, GPU calls **0**.
The measurement script adds explicit fixture/cache/startup labels to its own
reports; generic `evaluate` does not supply those labels automatically.

Artifacts: `D:/contextvoice-data/runs/review-eval/fixture-evidence.json` records
all ten JSON-report paths, their summaries, the real-WAV reference-oracle report,
and the forged-count/unknown-status reproductions. Generated WAVs and reports
remain on D: and are not committed.

## Reproduction and test status

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONPYCACHEPREFIX = 'D:\contextvoice-data\cache\review-eval-pycache'
$env:NUMBA_CACHE_DIR = 'D:\contextvoice-data\cache\review-eval-numba'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$reviewPython = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $reviewPython -m pytest tests/eval tests/eval_review -q -rx -o cache_dir=D:/contextvoice-data/cache/review-eval-pytest --junitxml=D:/contextvoice-data/runs/review-eval/pytest.xml
& $reviewPython tests/eval_review/run_fixture.py
& $reviewPython -m ruff check tests/eval_review
```

Final combined result after rebasing onto main `4f596d9`: **88 passed, 5 xfailed,
54 subtests passed in 5.55 s**; no ordinary skips or unexpected failures. The
evaluation production files remained unchanged across the rebase. The review directory alone
contains **53 passing cases and 5 strict expected failures**. Five xfails cover
R1, the two R2 import defects, R3, and R4. They keep unresolved findings visible;
they are not evidence that those contracts are correct. `strict=True` makes a
future unexpected pass fail the suite until the associated review/test expectation
is deliberately updated. Ruff checks passed. No dependencies were installed.

Production fixes requested above belong to the evaluation/lead owners. This
review branch intentionally changes no evaluator, shared module, or pyproject.
