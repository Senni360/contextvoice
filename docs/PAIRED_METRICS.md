# Offline paired benchmark companions

`scripts/benchmark_pairs_run.py` consumes **existing inference output only**. It
reads `manifest.jsonl` and scoring-only `records.jsonl`, joins by exact ID, and
never runs inference, loads audio, changes context, or sends labels to a model.
No paid calls, GPU, downloads, or new dependencies are required.

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/benchmark-pairs/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$python='D:/contextvoice-data/lead-check-venv/Scripts/python.exe'
& $python scripts/benchmark_pairs_run.py `
  --dataset D:/contextvoice-data/datasets/hearincontext-english `
  --benchmark hearincontext `
  --reports D:/contextvoice-data/runs/baselines-real/HEAR-RUN/report.json `
  --output D:/contextvoice-data/runs/benchmark-pairs/hear-scored.json
```

Substitute an actual run path: `HEAR-RUN` is a placeholder, not a delivered run.
Use `--benchmark ami` and the `ami-technical-test` directory for AMI. Reports can
be evaluation JSON (`kind=evaluation`, `utterances`), baseline harness JSON
(`kind=baseline_run`, dataset/variant `results` pointing to output JSONL), or a
single per-variant output JSONL. Multiple reports produce matched-parent
between-report deltas for HearInContext. A running harness can be inspected via
its flushed per-variant JSONL; incomplete groups require `--allow-unpaired`.
CLI output must be on D: and must not already exist. Seed defaults to 42 and
bootstrap draws to 5000. Inputs and dataset files are read-only. Evaluation
manifest-hash agreement is recorded when present (a subset manifest may differ);
references, targets and IDs are always checked. Audio content is not reverified.

## Case policy and distinct metrics

Lexical metrics apply Python Unicode `casefold()` to both text and term, then
perform a literal match bounded by Unicode word characters. Internal spaces and
punctuation remain literal. This is neither fuzzy matching nor WER normalization:
`Erie` matches `erie`; `erieish` does not. Existing strict written TermAcc uses
the original case-sensitive terms and references and remains separate. WER uses
the existing evaluator's NFKC/lowercase/punctuation normalization.

For HearInContext, each successful row gets:

- **Branch recall:** whether the sidecar `branch_word` appears under this lexical
  policy, regardless of the generic context target list.
- **Competing-branch error:** whether the other candidate appears. A hypothesis
  containing both candidates scores a hit and an error.
- **Exclusive branch accuracy:** branch present and competing candidate absent.
- **Strict written TermAcc:** generic manifest targets only, never silently
  expanded to lowercased sidecar labels. Lexical generic TermAcc is also reported
  but is not a substitute for branch recall.

The frozen subset contains 320 records, **40 unique waveforms and 20 parents**,
two branches, two voices, and C0/C1/C3/U. There are 80 rows per condition. Generic
targets cover only 66 C3 rows and none of C0/C1/U; a zero false-alarm count against
empty context vocabulary cannot establish absence of homophone errors. The base
report's metrics/summary remain available for inspection; the companion does
not reinterpret empty-vocabulary TermFA as evidence of safety. HearInContext is
publisher TTS, and C0's contradictory paired references are acoustically ambiguous.

AMI adds explicitly named **`lexical_term_acc_case_insensitive`**, preserving
strict written TermAcc, WER, per-row timing fields, base summaries, and measured
stage-latency summaries. Meeting and speaker strata come only from the scoring
sidecar. The fixed vocabulary is recorded in the companion JSON. It has 22
entries; overlapping `REMOTE` and `REMOTE CONTROL` can count one phrase twice.
The 201 target-list entries are labels, not 201 independent mentions. AMI's 160
rows are real meeting recordings from seven meeting sessions and eight speakers,
a narrow technical selection. No independent-row confidence interval is added.

## Pairing, uncertainty, coverage

Source validation requires each HearInContext parent to have exactly two
branches × two voices × four conditions, with matching audio across conditions.
IDs must match exactly between manifest and sidecar. Output IDs must be unique
and belong to that dataset; original reference/target lists must agree with the
source. Empty hypotheses are valid successful outputs and score misses.

The default rejects output selection that cuts a parent group. Selecting fewer
**whole** parents is accepted and missing-parent IDs are disclosed; estimates
apply only to that subset. `--allow-unpaired` explicitly labels partial sampling
`unpaired_descriptive_only`: descriptive counts include all rows, while paired
inference excludes incomplete parents. Every row failure remains visible; it
excludes the **whole parent** from paired inference across all four conditions,
not just the failed branch/voice. Such exclusions can bias estimates and must
be read alongside full attempted/succeeded/failed counts.

Condition summaries report successful-row rates, conservative branch recall
over all attempted rows (failures count as misses), and competing-error bounds
allowing failed rows to be either errors or non-errors. Missing IDs are reported
separately and are not called attempted failures. No score is fabricated for
missing reports, missing conditions, or zero-target strata: values are `null`.

For paired inference each parent contributes four branch/voice outcomes per
condition. The mean across those four is one cluster value. Bootstrap draws
resample **parents with replacement**, keeping all branches/voices/conditions
and using the same sampled parents for both sides of each delta. Reported C1−C0,
C3−C0, and U−C0 estimates are separate; C3 gains are not pooled with C1. Multiple
reports compare right minus left per condition on the intersection of complete
successful parents, recording excluded parent IDs on both sides.

Intervals are percentile 95% CIs. Fewer than two eligible parents yields no CI;
zero parents yields no estimate. These are sampling intervals over the selected
parents, not evidence of broad speaker/domain generalization or independence of
320 records. The paired metric field names are `branch_hit`,
`competing_branch_error`, and `exclusive_branch_correct` (means of row indicators).

Latency is retained as reported, not timed by the scorer. Fresh end-to-end timing
excludes cache replays. Stage latencies retain their upstream semantics; the
base report and per-row cache/timing fields must be consulted to distinguish
fresh measurements from historical cache timing. No unmeasured default zero is
invented. Scoring hashes manifest, sidecar, report and referenced output logs.

## Offline tests and scripted demonstrations

```powershell
$env:TEMP='D:/contextvoice-data/runs/benchmark-pairs'
$env:TMP=$env:TEMP
& $python -m pytest tests/benchmark_pairs -q -p no:cacheprovider `
  --basetemp D:/contextvoice-data/runs/benchmark-pairs/pytest
& $python -m ruff check scripts/benchmark_pairs_run.py tests/benchmark_pairs
```

Fixtures exercise contradictory homophones, uppercase AMI, both-candidate
outputs, unpaired sampling, whole-parent error exclusion, matched-report pairing,
parent bootstrap extremes, duplicate/unknown IDs, source imbalance, altered
references/targets, and malformed JSON. Any generated reference/lowercase output
demonstration must use `--scripted`, which labels the artifact
`SCRIPTED_TEST_ARTIFACT_NOT_ASR`. Its perfect lexical recall is a scorer test,
never an ASR performance claim. Marked scripted input is rejected without that
flag. Real results belong in `docs/results/PAIRED*.md`
only after an actual output report exists.
