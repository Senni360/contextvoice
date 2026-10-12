# Paired benchmark scoring status — 2026-10-12

Owner: `w/benchmark-pairs`. This is an offline scorer implementation report.
**Actual HearInContext/AMI ASR quality and latency: not measured here.**
At 2026-10-12 15:36:08 UTC no `hearincontext*` or `ami*` inference-output JSONL
was present anywhere under `D:/contextvoice-data/runs/baselines-real`. Available
reports concerned coding-pilot runs; they were not substituted for these
benchmarks. No inference, GPU, network, paid calls, installs, or shared-file
changes were made. Spend: **$0**. No new dependencies.

## Delivered scorer and validation

`scripts/benchmark_pairs_run.py` adds scoring-only source joins, explicit
casefolded lexical metrics, condition/voice strata, complete-parent paired
estimates, parent-cluster bootstrap CIs, matched-parent comparisons between
reports, and AMI meeting/speaker strata. Strict written TermAcc, normal WER,
upstream report summaries, per-row base metrics and timing fields are retained.
Source/reference/target/ID mismatches, duplicate IDs, malformed JSON and invalid
latencies are rejected. Partial-parent output sampling is rejected by default
or explicitly labeled by `--allow-unpaired`; whole parents with failures are
excluded from paired inference and their IDs/counts remain visible.

The first implementation commit was made about six minutes after the first
tool call, within the requested 30 minutes. The branch was cleanly rebased onto
the newer main fixes at `3bc75c3`; no main edits or pushes were made. Only owned
script/test/document paths are changed.

Offline verification with `D:/contextvoice-data/lead-check-venv/Scripts/python.exe`,
own-worktree `PYTHONPATH`, D: pytest temporary paths and disabled bytecode/cache:

- `tests/benchmark_pairs`: **20 passed** after final scorer provenance checks.
- Combined `tests/benchmark_pairs tests/eval`: **55 passed, 54 subtests passed**
  after the rebase; the last change only added benchmark/draw validation and
  scorer SHA256, followed by the 20-test scorer rerun.
- Ruff on owned script/tests: **passed**.
- Both frozen public datasets loaded and both companion CLI runs completed.

The adversarial homophone fixture uses the same audio for contradictory
`Erie`/`eerie` references. A constant C0 answer yields branch recall 0.5 and
competing error rate 0.5. Correct lowercase answers yield C3 lexical branch
recall 1.0 and strict written TermAcc 0.5. Whole-parent C3−C0 difference is 0.5;
the two identical scripted parent effects produce the trivial CI [0.5, 0.5].
These are **scripted unit tests, not model measurements**. Another test confirms
two parent means [0, 1] produce CI [0, 1], not an independent-eight-row interval.

## Frozen inventory observed by the scorer

HearInContext: **320 records, 40 unique audio paths, 20 complete parents**, two
branches × two voices × C0/C1/C3/U, 80 rows per condition. Generic targets cover
**66 C3 rows** and zero C0/C1/U rows. This is publisher TTS; C0 has contradictory
homophone references. All branch labels occur in references under the declared
casefold policy. Source audio content was not independently reverified by this
scorer (the data-review inventory contains the earlier waveform audit).

AMI: **160 records, 160 unique audio paths, 201 target-list entries**, seven
meetings, eight speakers and the fixed 22-term vocabulary. Overlapping targets
remain overlapping labels; lexical TermAcc does not assert independent mentions.
AMI is real meeting audio from a narrow technical subset.

Manifest SHA256, HearInContext:
`130680d36cd9d26c43e2f0ff51528ef65a9d67b79ea496e837661ab2300b98df`.
Scoring-sidecar SHA256:
`e8ab4758dba0a1b41f2742e4d4a0759cee3d1e76e1209763acd68c350ee3832c`.

Manifest SHA256, AMI:
`3eee0c99747dd4c42e342884fd16daa78164b532a279e0c4d586a381b5187f04`.
Scoring-sidecar SHA256:
`e27bf47bff4e8e54e2ed610fe442ca217533dc892600154249d5961244ef0138`.

## Scripted case-policy demonstrations on D:

These output transcripts were generated directly from preserved references,
**without listening to audio or calling any recognizer**. HearInContext output
is `reference.upper()`; AMI output is `reference.lower()`. Each input row carries
`measurement=SCRIPTED_TEST_ARTIFACT_NOT_ASR` and both CLI runs used `--scripted`.
The scorer refuses marked scripted inputs without that explicit labeling flag.

Artifacts:

- `D:/contextvoice-data/runs/benchmark-pairs/hearincontext-SCRIPTED-case-policy-output.jsonl`
- `D:/contextvoice-data/runs/benchmark-pairs/hearincontext-SCRIPTED-final.json`
- `D:/contextvoice-data/runs/benchmark-pairs/ami-SCRIPTED-case-policy-output.jsonl`
- `D:/contextvoice-data/runs/benchmark-pairs/ami-SCRIPTED-final.json`

HearInContext scripted output: 320/320 successful scoring rows; branch recall
1.0 and competing errors 0.0 in **each** condition; C3 strict written TermAcc
0.0 over 66 targets, lexical generic TermAcc 1.0; WER 0.0. C0/C1/U generic
TermAcc is `null` because those target lists are empty. All 20 parents retained.

AMI scripted output: 160/160 successful scoring rows; strict written TermAcc
0.0, case-insensitive lexical TermAcc 1.0 over 201 labels; WER 0.0. Meeting and
speaker strata retain all seven/eight source strata. **Latency is unmeasured**
for both demonstrations: zero measured rows and `null` mean/percentiles. These
numbers demonstrate casing policy only and must never be reported as ASR results.

Final companion artifacts include the scorer source SHA256 and input/source
hashes. Earlier `*-companion.json` and `*-validated.json` files are development
snapshots; use `*-final.json` for this status report.

## Actual scoring when reports arrive

Use the CLI in `docs/PAIRED_METRICS.md` with the real report path, **without
`--scripted`**, writing a new file under `D:/contextvoice-data/runs/benchmark-pairs`.
Baseline `report.json` filters results by the dataset directory name and scores
every listed variant; a still-running row log can be supplied directly with
`--allow-unpaired` if necessary. Pair only common complete successful parents;
inspect omitted/failed IDs and successful/attempted rates before interpreting
gains. Report C1, C3 and U separately against C0. No sampling CI is meaningful
for fewer than two parents, and no report means no ASR score. Scoring is ready;
producing real inference output remains the baseline worker's responsibility.
