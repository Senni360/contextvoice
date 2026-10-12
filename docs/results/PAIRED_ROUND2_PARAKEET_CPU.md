# ROUND2 paired companion: existing Parakeet CPU outputs

Scored 2026-10-12 at 16:17 UTC using the hardened schema-2 companion on
`w/benchmark-pairs-fix`. This worker performed offline scoring only: $0, no
inference, GPU, network, model downloads, additional dependencies or subagents.
The baseline owner produced the existing inference logs. Ground-truth sidecars
were read only after inference for this scoring step and never passed to a model.

Declared configuration: `nemo-parakeet-tdt-0.6b-v3`, CPU, two threads, seed 42,
`downstream_hints=false`. Both plain and aliases rows declare
`asr_context_applied=false`. Aliases is postprocessing of the same ASR outputs,
not an independent ASR model or conditioned ASR experiment.

## Available model: Parakeet, HearInContext, all 20 parents

Input report:
`D:/contextvoice-data/runs/baselines-real/hear-parakeet-cpu/report.json`.
Scoring dataset:
`D:/contextvoice-data/runs/baselines-real/freeze-wave1/hearincontext-english`.
Companion:
`D:/contextvoice-data/runs/benchmark-pairs-fix/hear-parakeet-cpu-scored-v2.json`.

Both variants have 320/320 successful rows, zero errors or missing IDs, all
20 complete successful parents and 40 unique publisher-TTS waveforms. There
are 80 rows per condition, comprising two branches × two voices × 20 parents.
There are no parent exclusions. Rates below have successful and attempted
denominators equal because every row succeeded.

| Variant | Condition | Branch recall | Competing-branch error | Exclusive accuracy | Strict written targets | Lexical targets | WER |
| --- | --- | --- | --- | --- | --- | --- | --- |
| plain | C0 | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | null (0 targets) | null (0 targets) | 45/532 = 8.4586% |
| plain | C1 | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | null (0 targets) | null (0 targets) | 45/532 = 8.4586% |
| plain | C3 | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | 32/66 = 48.4848% | 36/66 = 54.5455% | 45/532 = 8.4586% |
| plain | U | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | null (0 targets) | null (0 targets) | 45/532 = 8.4586% |
| aliases | C0 | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | null (0 targets) | null (0 targets) | 45/532 = 8.4586% |
| aliases | C1 | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | null (0 targets) | null (0 targets) | 45/532 = 8.4586% |
| aliases | C3 | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | 36/66 = 54.5455% | 36/66 = 54.5455% | 45/532 = 8.4586% |
| aliases | U | 37/80 = 46.25% | 37/80 = 46.25% | 37/80 = 46.25% | null (0 targets) | null (0 targets) | 45/532 = 8.4586% |

Each condition/variant has zero outputs containing both candidates and six
outputs containing neither. Female-voice rows have 18/40 branch hits and
18/40 competing errors (45%); male-voice rows have 19/40 of each (47.5%).
These descriptive voice counts recur separately in each of C0/C1/C3/U.

Parent bootstrap: 5,000 draws, seed 42, percentile 95% interval. Each draw
resamples 20 whole parents; each parent's four branch/voice outcomes stay
paired across conditions. For **each condition and each variant**, branch
recall, competing-error rate and exclusive accuracy have estimate 46.25%
and CI **[40%, 50%]**. No 320-independent-row interval is used.

| Variant | Separate paired contrast | Branch-recall delta, 95% CI | Competing-error delta, 95% CI | Exclusive-accuracy delta, 95% CI | Parents |
| --- | --- | --- | --- | --- | --- |
| plain | C1 minus C0 | 0 pp [0, 0] | 0 pp [0, 0] | 0 pp [0, 0] | 20 |
| plain | C3 minus C0 | 0 pp [0, 0] | 0 pp [0, 0] | 0 pp [0, 0] | 20 |
| plain | U minus C0 | 0 pp [0, 0] | 0 pp [0, 0] | 0 pp [0, 0] | 20 |
| aliases | C1 minus C0 | 0 pp [0, 0] | 0 pp [0, 0] | 0 pp [0, 0] | 20 |
| aliases | C3 minus C0 | 0 pp [0, 0] | 0 pp [0, 0] | 0 pp [0, 0] | 20 |
| aliases | U minus C0 | 0 pp [0, 0] | 0 pp [0, 0] | 0 pp [0, 0] | 20 |

Between-report aliases-minus-plain contrasts match all 20 successful parents,
with no left/right exclusions. Every one of the three branch metrics has
0 pp delta and [0, 0] CI **separately in C0, C1, C3 and U**. Four of the
320 hypotheses change spelling after aliases; zero change under casefold.
The strict C3 gain is therefore a spelling gain, not lexical disambiguation.

Plain aggregate WER is 180/2128 = 8.4586%, duplicated across four conditions.
Only 40/320 plain rows have fresh E2E timing: mean 778.9461 ms, median
509.8253 ms, p95 730.9206 ms; 280 reuse cached ASR. Fresh ASR stage timing has
40 samples, mean 739.4325 ms. All 320 aliases rows reuse cached ASR and have
zero fresh E2E samples. Aliases postprocessing has 320 reported stage samples,
mean 0.2415 ms; that is not full pipeline latency. Fresh samples follow cache
encounter order, not a balanced per-condition latency experiment.

## Available model: Parakeet, AMI, 12-row subset only

Input report:
`D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/report.json`.
Scoring dataset:
`D:/contextvoice-data/runs/baselines-real/freeze-wave1/ami-technical-test`.
Companion:
`D:/contextvoice-data/runs/benchmark-pairs-fix/ami12-parakeet-cpu-scored-v2.json`.

Each variant succeeds on the same 12/160 frozen rows, with zero errors and
148 IDs not attempted. The subset has 15 target-list entries, five represented
meeting sessions and six represented speakers. Full source inventory remains
160 recordings, 201 target-list entries, seven sessions, eight speakers and
22 fixed-vocabulary terms. The companion records every missing ID.

| Variant | Strict written TermAcc | Lexical case-insensitive TermAcc | WER | Cached rows | Fresh E2E samples / mean |
| --- | --- | --- | --- | --- | --- |
| plain | 0/15 = 0% | 15/15 = 100% | 8/185 = 4.3243% | 0/12 | 12 / 640.9179 ms |
| aliases | 15/15 = 100% | 15/15 = 100% | 8/185 = 4.3243% | 12/12 | 0 / null |

All 12 alias hypotheses differ in spelling, with zero casefold changes. These
are actual imported ASR outputs, not scripted perfect-score fixtures. The
perfect lexical score applies only to these 15 labels on 12 selected rows;
it is not a full-AMI score or evidence of 15 independent mentions. Overlapping
`REMOTE`/`REMOTE CONTROL` labels can count one phrase twice. No row CI is added.

Strata below share identical lexical/WER counts for plain and aliases. Strict
hits are zero for plain and equal the lexical-hit count for aliases. Every
represented stratum has zero failures. Unrepresented source strata stay null.

| Meeting | Rows | Lexical hits / targets | Word errors / reference words |
| --- | --- | --- | --- |
| EN2002a | 3 | 3/3 | 4/40 |
| EN2002b | 1 | 1/1 | 0/23 |
| EN2002c | 1 | 1/1 | 1/15 |
| EN2002d | 0 | null | null |
| ES2004a | 3 | 4/4 | 0/39 |
| ES2004b | 4 | 6/6 | 3/68 |
| ES2004c | 0 | null | null |

| Speaker | Rows | Lexical hits / targets | Word errors / reference words |
| --- | --- | --- | --- |
| FEE013 | 2 | 2/2 | 1/40 |
| FEE016 | 4 | 7/7 | 0/54 |
| FEO070 | 0 | null | null |
| FEO072 | 1 | 1/1 | 0/10 |
| MEE014 | 0 | null | null |
| MEE071 | 1 | 1/1 | 1/15 |
| MEE073 | 3 | 3/3 | 4/53 |
| MEO015 | 1 | 1/1 | 2/13 |

## Provenance, validation and remaining limitations

The schema-2 imports preserve original report metadata/config/selection plan,
row execution declarations, hashes, cache-stage metadata and historical timing.
The legacy baseline reports do not declare the hardened `execution_mode`,
`startup_mode`, `benchmark_eligibility` or `reference_exposure` fields: those
classifications remain **unknown**, not guessed from scores. Explicit model
configuration and row cache flags are retained separately. A retained
declaration/hash is not independent execution or reference-safety proof.

Every imported row passes the shared evaluator validator. All 320 rows in each
Hear variant and all 12 rows in each AMI variant lack a complete `context_terms`
snapshot and receive `reference_hypothesis_only_FA_completeness_unverified`.
Their zero base TermFA must not be treated as proof of no homophone errors or
complete false-alarm evidence. Branch errors above use sidecar candidates.

Hear has acoustically contradictory paired references over the same waveforms,
publisher TTS, only 20 parents and a narrow English sample. Generic C3 targets
cover only 66/80 rows; C0/C1/U have zero generic targets. The available ASR
configuration ignores context, so these results cannot establish the effect
of conditioned inference. Repeated/cache-reused rows are not independent
inference trials. Aliases introduces no lexical improvement in either dataset.

No Whisper public report, full 160-row AMI output, conditioned Hear ASR output
or independent repeated-startup experiment was available at scoring time.
Those measurements remain pending with the baseline owner. This worker cannot
run inference under the assigned $0/no-GPU/no-network-model scope.

Owner/evaluator checks after clean rebase onto main `9098a98`: **113 passed,
54 subtests passed**, including **49 owner scorer tests**. Ruff and
`git diff --check` pass. Four independent companion tests, including both
ROUND2 regressions, pass against this scorer with `--runxfail`; review files
and their strict-xfail markers were left unchanged. Their import helper was
redirected in memory to the worker script because it otherwise loads the
review worktree's original script. JUnit artifacts:
`D:/contextvoice-data/runs/benchmark-pairs-fix/owner-eval.xml` and
`D:/contextvoice-data/runs/benchmark-pairs-fix/independent.xml`.

Independent offline arithmetic/hash checks are in
`D:/contextvoice-data/runs/benchmark-pairs-fix/measurement-verification.json`:
recomputed 37/80 branch hits and competing errors per condition using literal
casefold boundary matching, verified unchanged casefold hypotheses between
variants, and rechecked input-log/report/manifest hashes. Full metadata, rows,
meeting/speaker and condition/voice strata remain in companion JSON on D:.

## Reproduction and pinned inputs

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/benchmark-pairs-fix/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:CUDA_VISIBLE_DEVICES=''
$python='D:/contextvoice-data/venv/Scripts/python.exe'
$frozen='D:/contextvoice-data/runs/baselines-real/freeze-wave1'
& $python scripts/benchmark_pairs_run.py --dataset "$frozen/hearincontext-english" `
  --benchmark hearincontext `
  --reports D:/contextvoice-data/runs/baselines-real/hear-parakeet-cpu/report.json `
  --output D:/contextvoice-data/runs/benchmark-pairs-fix/hear-reproduced.json
& $python scripts/benchmark_pairs_run.py --dataset "$frozen/ami-technical-test" `
  --benchmark ami `
  --reports D:/contextvoice-data/runs/baselines-real/public12-parakeet-cpu/report.json `
  --output D:/contextvoice-data/runs/benchmark-pairs-fix/ami12-reproduced.json
```

Use new output filenames; the scorer refuses overwrites. No `--scripted` flag
was used for these real imported reports. Defaults: seed 42 / 5,000 parent draws.

| Pinned input | SHA-256 |
| --- | --- |
| Scorer | `ccc5c71f1ff7c79074309e9473df94f4792147837760b17cb6a9a700c7fbb2eb` |
| Hear manifest | `130680d36cd9d26c43e2f0ff51528ef65a9d67b79ea496e837661ab2300b98df` |
| Hear scoring sidecar | `e8ab4758dba0a1b41f2742e4d4a0759cee3d1e76e1209763acd68c350ee3832c` |
| Hear input report | `013e530b2b7d101511169cf693abcc15e08b0892861aeaeb7b168da09682db53` |
| Hear plain log | `c3ab65a3a37ecfa2cfc496dbe6c3828afebe0799c8dc6f6f6434806875cd3493` |
| Hear aliases log | `1f587e3ea0329ff5eacbaadfd29b93875c2fedc1e10dc496ede2aefa499eade8` |
| AMI manifest | `3eee0c99747dd4c42e342884fd16daa78164b532a279e0c4d586a381b5187f04` |
| AMI scoring sidecar | `e27bf47bff4e8e54e2ed610fe442ca217533dc892600154249d5961244ef0138` |
| AMI input report | `3fdf325a092dc6a57f8af3175f5532a024e43e7e11dcd6f95bd68df026a64c26` |
| AMI plain log | `297420a45e10c3d0dcc863b4ab8388efa42369d24f7898344d7d54ec9c3f6dca` |
| AMI aliases log | `f7b39b68d223bc702dd78aa6d697c0e13b5b7a31d912284837425c020b250738` |
