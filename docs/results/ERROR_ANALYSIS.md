# Error analysis of recorded outputs

Evidence snapshot: 2026-10-12T16:56:43.412669+00:00. Offline analysis, $0 spend, no inference, GPU, network,
model execution, installations or parameter selection. `145` separate method/split
groups and `571` pinned source files; full denominators are in
`D:/contextvoice-data/runs/error-analysis/current/denominators.tsv`.

## Selection and measurement contract

Every exposed pilot row is exploratory, including its original nine TEST labels. The full holdout
is **171 records / 234 targets**, excluding nine written-or-spoken pilot overlaps. No holdout
examples or term names appear here. New holdout output cannot select thresholds or prompts.
Controls TEST figures are descriptive; previous reviews exposed some of that set. Synthetic voices,
repeated templates and clean/noise pairs limit independence. Source-selected public subsets are not
full-dataset estimates. DEV examples below are observations, not requests to change frozen policies.

Scores use shared Unicode-word-bounded, literal case-sensitive TermAcc/FA and normalized WER.
Case-only, tokenized identifier orthography and lexical-or-missing categories are mutually exclusive;
the last category does not prove a semantic error. New false terms are per-record set differences
against recorded base ASR using the **same context inventory**. Case-sensitive FA can count a
capitalization change in an ordinary word; it is not automatically a novel semantic insertion.
Hints compare against matched unhinted outputs where available; unpaired hints have no attributed
new-FA denominator. No ASR backends, subsets, fusion revisions or timing regimes are pooled.
Decoder reports do not expose original per-record full-context byte hashes; their derived inventory hashes and fixed within-report methods are matched, and current source contexts are snapshotted and inventory-checked. Historical summary/snippet bytes cannot be independently reconstructed. Fusion's recorded full-context/source/phone snapshot hashes and resolver's input/output hashes are verified.

## Completed full DEV GPU ASR

| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |
|---|---:|---:|---:|---:|
| plain | 420 | 122/741 | 25 / 0 / 25 | 1616/4023 |
| hints | 420 | 216/741 | 23 / 10 / 13 | 1389/4023 |

Plain's 619 misses comprise **78 case-only,
416 orthography and 125 lexical/missing** errors.
Hints leave 525 misses; this is an ASR-prompt comparison, not phone evidence.
Common plain DEV misses: `setCharset` (9), `utils.js` (9), `createApplication` (8), `vite.config.ts` (8), `view.js` (8), `sendStatus` (7), `sendFile` (7), `mounted_app` (6).

## Pilot decoder: each method uses the same recorded CT2 tiny.en n-best/audio/context

DEV (21 clips, 39 targets):

| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |
|---|---:|---:|---:|---:|
| baseline | 21 | 12/39 | 0 / 0 / 0 | 68/248 |
| nbest | 21 | 13/39 | 0 / 0 / 0 | 64/248 |
| context_exact | 21 | 30/39 | 3 / 3 / 0 | 41/248 |
| context_llm | 21 | 30/39 | 0 / 0 / 0 | 41/248 |
| phone_only | 21 | 18/39 | 0 / 0 / 0 | 63/248 |
| phone_default | 21 | 12/39 | 0 / 0 / 0 | 68/248 |
| phone_llm | 21 | 23/39 | 0 / 0 / 0 | 56/248 |

Original TEST label (9 clips, 10 targets), **exploratory pilot; descriptive only**:

| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |
|---|---:|---:|---:|---:|
| baseline | 9 | 0/10 | 1 / 0 / 1 | 38/96 |
| nbest | 9 | 0/10 | 1 / 0 / 1 | 38/96 |
| context_exact | 9 | 4/10 | 6 / 5 / 1 | 30/96 |
| context_llm | 9 | 4/10 | 4 / 3 / 1 | 30/96 |
| phone_only | 9 | 2/10 | 3 / 2 / 1 | 35/96 |
| phone_default | 9 | 0/10 | 1 / 0 / 1 | 38/96 |
| phone_llm | 9 | 3/10 | 3 / 2 / 1 | 35/96 |

No-phone lexical+LLM recovers 18 DEV targets: 17 orthographic and one case-only, zero lexical
recoveries. Research phone+LLM recovers 11: nine orthographic and two lexical/missing. Its
**16/16 remaining DEV misses**
have no exact target in the recorded research phone candidates. Candidate presence is required
for constrained selection; absence is not proof that speech lacked the term. The default 50% phone
coverage gate leaves every pilot output unchanged. Reversed-phone control does too. Research
phone-only vs lexical mapping differs on 16/21 DEV and 6/9 original TEST outputs; these methods
also differ in policy/candidate generation, so this is a conditional contrast, not isolated acoustic gain.
Same-backend PyTorch tiny.en trie: DEV zero/frozen strength2 = 12/39 → 13/39, zero FA;
original TEST = 0/10 → 0/10, FA 1 → 2 across nine clips. CT2 is a different backend.

## Guarded fusion and resolver controls

Frozen fusion with actual recognized phones vs its no-phone ablation: **0/30 output changes**,
31/49 hits, three false terms (two new, one preexisting ASR false term). DEV 28/39, original TEST
3/10. All 19 gained targets are orthographic. The two new false terms are generic code phrase
rewrites; the single preexisting term must not be attributed to fusion. Same frozen configuration,
audio hashes and contexts; this is the direct phone ablation.

Clean controls, guarded fusion:

| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |
|---|---:|---:|---:|---:|
| baseline | 56 | 3/10 | 0 / 0 / 0 | 25/387 |
| guarded_fusion | 56 | 3/10 | 0 / 0 / 0 | 25/387 |

| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |
|---|---:|---:|---:|---:|
| baseline | 69 | 0/15 | 0 / 0 / 0 | 32/468 |
| guarded_fusion | 69 | 2/15 | 0 / 0 / 0 | 28/468 |

Frozen resolver v3 DEV:

| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |
|---|---:|---:|---:|---:|
| base_unhinted | 56 | 3/10 | 0 / 0 / 0 | 25/387 |
| biased_asr | 56 | 6/10 | 21 / 21 / 0 | 39/387 |
| biased_rich_resolver | 56 | 10/10 | 0 / 0 / 0 | 20/387 |
| context_rich_resolver | 56 | 10/10 | 0 / 0 / 0 | 20/387 |

Frozen resolver v3 TEST, descriptive:

| Method | Clips | Exact targets | FA total / new / retained | WER errors/words |
|---|---:|---:|---:|---:|
| base_unhinted | 69 | 0/15 | 0 / 0 / 0 | 32/468 |
| biased_asr | 69 | 15/15 | 17 / 17 / 0 | 36/468 |
| biased_rich_resolver | 69 | 12/15 | 10 / 10 / 0 | 30/468 |
| context_rich_resolver | 69 | 12/15 | 6 / 6 / 0 | 22/468 |

Resolver TEST negative-insertion clips: biased ASR 17/54, biased rich 7/54, context rich 3/54.
Its five DEV lexical recoveries include semantic alias corrections, whereas identifier spacing/case
gains in coding/public data do not demonstrate semantic intent recovery.

The older, unguarded decoder controls artifact is a separate fusion revision: 138 clips (69
clean/noise requests), baseline 0/30 targets and zero FA; lexical mapping 6/30 and **92 new FA**;
lexical+LLM 6/30 and **53 new FA**. Of those 53, 40 are strict case-only reference variants. All
138 lack recognized phones; missing-phone abstention is not acoustic accuracy. The source-selected
phone controls have six DEV and six TEST clips, all negative: zero phone-method new FA, but no
positive-recall denominator. These overlap the larger controls and are never pooled.

## Public recordings: dataset-specific alias behavior

| Recorded Parakeet CPU subset | Clips | Plain → aliases targets | New false terms | WER errors/words |
|---|---:|---:|---:|---:|
| HearInContext English | 320 | 32/66 → 36/66 | 0 | 180/2128 unchanged |
| AMI technical | 12 | 0/15 → 15/15 | 0 | 8/185 unchanged |
| ContextASR English | 12 | 34/86 → 38/86 | 0 | 208/1317 unchanged |
| LibriSpeech test-clean negative control | 12 | no targets | 0 | 7/387 unchanged |

Every gained public target is case-only. These are not lexical or acoustic recoveries. HearInContext
has 254 negative clips; LibriSpeech has 12. Zero insertions describe these observed denominators.

## Production absent-target confounding

| Split | Clips | Production full coverage | Standin full coverage | Production top16 |
|---|---:|---:|---:|---:|
| dev | 420 | 412/741 | 741/741 | 39/741 |
| heldout_test | 171 | 140/234 | 234/234 | 6/234 |

Synthetic references were generated from standin contexts; production misses reflect a different
candidate inventory. **329/741 DEV targets** are absent from production context; 291 of 619 plain
ASR misses are absent. Identical 420 plain hypotheses score 25 FA under standin and 217 under
production: changing the context inventory changes FA even without any output change. These
217 are preexisting ASR matches under production scoring, not 217 new fusion insertions.
Production hints: **128/420 completed DEV clips, 49/222 targets, 56 false terms (15 new relative to matched unhinted ASR)**; source report status `interrupted`. Remaining outputs
are pending until all planned rows complete. Do not compare a partial hints subset to all 420 plain rows.

## Five representative DEV examples

- **synth-zod-0000 (context_exact)**: reference “Can you refactor the z4Schema in index.ts to use InferInput and InferOutput for better type safety?”; base “Can you refactor the Z4 schema in index.ts to use in fur input and in fur output for better type safety?”; output “Can you refactor the z4Schema in index.ts to use in fur input and in fur output for better type safety?”. The lexical errors `in fur input/output` remain; restoring `z4Schema` does not recover `InferInput` or `InferOutput`. Those two targets are absent from recorded phone candidates.
- **synth-pydantic-0002 (context_exact)**: reference “Add unit tests for the `Field` class to cover edge cases and expected behavior.”; base “Add unit tests for the field class to cover edge cases and expected behavior.”; output “Add unit tests for the Field class to cover edge cases and expected behavior.”. `field` → `Field` is a case correction. Both phone-only and phone+LLM leave this target missed.
- **synth-flask-0001 (context_exact)**: reference “Can you help me write a template filter for Flask using the template_filter decorator?”; base “Can you help me write a template filter for Flask using the template filter decorator?”; output “Can you help me write a template_filter for Flask using The template_filter decorator?”. `template filter` → `template_filter` is code orthography. The generic first occurrence is also rewritten; `The` is a new strict case-sensitive false term, despite equivalent lowercase WER.
- **controls-v1-claude-integration-00-clean (context_rich_resolver)**: reference “Ask Claude to review the patch.”; base “As cloud to review the patch.”; output “As Claude to review the patch.”. `cloud` → `Claude` changes lexical identity and requires semantic intent; this is not code spacing. The unrelated ASR deletion `Ask` → `As` remains.
- **controls-v1-preferences-00-clean (biased_asr)**: reference “Please use state preferences for the map display.”; base “Please use state preferences for the map display.”; output “Please useState Preferences for the map display.”. Ordinary `use state preferences` becomes `useState Preferences`, a new false identifier. The frozen context resolver retains the original sentence on this DEV row.

## Metadata, latency and pending evidence

Full DEV ASR metadata declares engine `whisper`, model `large-v3-turbo`, device
`cuda`, beam `5`, requested compute type `None`,
local-files-only, max 16 hints, two-thread environment, CT2
`4.8.2` and faster-whisper `1.2.1`.
GPU inventory declares RTX 3060 12 GB. Component hashes, commit and complete settings are pinned
in summary metadata. A null requested compute type does not independently prove the actual
compute precision or checkpoint revision; no additional model/GPU job was run to audit it.

No completed performance-release CUDA output was present. Its delivery declares CUDA and joint quality/latency evidence pending; available smoke/session files use CPU tiny.en.
Some performance files carry requested float16/beam5 alongside `tiny_settings` declaring
tiny.en/int8/beam1/16 hints; use the actual engine settings when comparing. Plain smoke configured
with fusion `none` is distinct from guarded `auto` product behavior. Existing `auto` CPU performance
outputs precede later guard revisions and are not release validation for current code. Decoder
stage/cache replay timings are not fresh end-to-end latency; original recorded network timings
also cannot be added to median ASR/phone timings to construct E2E.

Completed independent 171-row accuracy outputs, complete matched production-context hint/fusion
outputs, and production GPU joint accuracy/latency remain **pending** in this snapshot. The runner
discovers new baseline row files on rerun; final decoder/fusion/resolver adapters preserve their
frozen revisions. It fails on source/metric identity mismatches rather than silently joining data.

## Reproduction and verification

From the error-analysis worktree, set `PYTHONPATH` to its `src` and use shared Python:

```powershell
$env:PYTHONPATH = (Get-Location).Path + '/src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/error_analysis.py --output D:/contextvoice-data/runs/error-analysis/current
& D:/contextvoice-data/venv/Scripts/python.exe scripts/error_report.py
```

Review `current/report.md`, then copy it to this owned document when artifacts complete. Pinned
source bytes, configs/hashes, aggregates, contrasts and TSV stay on D:. `dev-records.json` contains
DEV only; TEST examples remain in original restricted evidence snapshots, never in worker-facing
examples. Offline integrity tests cover case/boundary/symbol scoring, false-term attribution,
duplicate/mixed split rejection, source snapshots, incompatible joins and TEST export suppression.
No new dependencies or shared-file changes.
