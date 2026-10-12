# Conservative fusion: cached DEV calibration and frozen reports

Measured 2026-10-12, CPU postprocess only, $0, no LLM/GPU/network/model inference.
Worktree `fusion-calibration`, policy commit `41b1731`; all artifact paths below
are under `D:/contextvoice-data/runs/fusion-calibration/`.

## Frozen policy

Default `FusionConfig(mode="conservative", exact_mappings=True,
ambiguous_spoken_forms=("use state", "click house"))`.
Single-word capitalization/semantic aliases become heard-first suggestions.
Code shape with matching letters/digits still permits orthographic restoration;
spelled-letter acronyms, snake names and fully spoken file extensions work.
Known common multiword phrases require explicit identifier mode or an independent
occurrence-scoped `alias_evidence` callback. Candidate order defines acceptance;
scores and identical phones do not establish homophone certainty.

`frozen-dev-v2.json`, saved **15:48:42 UTC before TEST/pilot evaluation**:
SHA-256 `184b8718b24e6f10bcc855c4cdb24f7a7ab40bef337087858b7e900af4cbf792`.
The earlier `frozen-dev.json` selected ASR-only after detecting additional DEV
click-house errors; it was superseded on DEV before any TEST evaluation. Exact
restoration remains enabled in the final freeze.

Selection source: cached `data-controls/whisper-tiny-cpu/predictions.jsonl`, `none`
variant only (unhinted tiny.en CPU). Independent project context loaded after ASR.
56 DEV clean clips, 46 negatives, 10 positive targets; no DEV phones/word timings
available in this plain-text recording. Objective rejects increased negative false
terms, total false terms or word errors, then maximizes target hits; ties prefer
defaults. The 32-setting acoustic grid was prepared but **not calibrated**.

## DEV selection evidence

| Policy on the same 56 cached DEV outputs | Hits | Negative insertions | False terms | WER errors/words |
| --- | ---: | ---: | ---: | ---: |
| ASR | 3/10 | 0/46 | 0 | 25/387 |
| Structural guard without common-phrase veto | 3/10 | 13/46 | 13 | 51/387 |
| Guard with `use state` veto only (initial DEV round) | 3/10 | 8/46 | 8 | 41/387 |
| **Frozen conservative policy** | **3/10** | **0/46** | **0** | **25/387** |
| Explicit identifier mode (diagnostic) | 10/10 | 36/46 | 36 | 52/387 |
| Exact mappings disabled (diagnostic) | 3/10 | 0/46 | 0 | 25/387 |

Ordinary DEV `Please use state preferences...` and `On the map, click house number...`
exposed the phrase ambiguities. Final selection preserves 43 suggestion spans,
whereas disabling mappings suppresses all of them. Artifacts: `controls-dev.json`
(initial round), `controls-dev-v2.json` (final round), source snapshots and freezes.

## Reports after freezing; no TEST selection

| Cached source/subset | N | ASR hits → fusion hits | False terms ASR → fusion | WER ASR → fusion |
| --- | ---: | ---: | ---: | ---: |
| tiny.en controls TEST, clean | 69 | 0/15 → 2/15 | 0 → 0 | 32/468 → 28/468 |
| Recorded n-best controls TEST, clean | 10 | 0/2 → 0/2 | 0 → 0 | 2/68 → 2/68 |
| Recorded n-best controls TEST, noise | 10 | 0/2 → 0/2 | 0 → 0 | 2/68 → 2/68 |
| Review's 40-record diagnostic, DEV+TEST paired | 40 | 2/8 → 2/8 | 0 → 0 | 12/274 → 12/274 |

Clean tiny.en TEST: negative insertion **0/54**; two useful accepted restorations
were `Move auth provider into the login/session module.` → `AuthProvider`.
Each n-best TEST condition has **0/8 negative insertions**. These two recognizers
and overlapping clips are separate measurements; do not pool them as independent
samples. Paired clean/noise are 10 unique requests, not 20 independent requests.

The previous unconditional 40-record mapping had 4/8 hits, **24 false terms** and
30/274 WER. The guard removes all 24 false terms and restores baseline 12/274 WER,
while retaining 26 suggestions and giving up its two unsupported positive aliases.
There is no semantic/homophone recovery gain asserted for this diagnostic.

Artifacts: `controls-test-frozen.json`, `paired-test-frozen.json`,
`review40-frozen.json`. Each references the same freeze SHA above. The review
source SHA remains `bd95e02de72a3dc43107decf37d8b2b9be9cbc158e0479d7626a622ac1720066`.
All source/audio/context identity checks passed; references were used only for scoring.

## Actual recognized-phone pilot, exploratory ALL

Source `decoder-real/pilot-nbest.jsonl`: 30 recorded utterances, 49 targets.
All 30 have matching actual audio SHA-256 and phonetics worker ONNX CPU caches
under `phonetics-real/cpu-onnx/phones`. Model
`iwillsolvehardestproblem/wav2vec2-xlsr-53-espeak-cv-ft-onnx`, revision
`1bc86aec48933fdced56df9e16bc132152d208e8`.
No G2P output was substituted for recognized acoustic phones.

| Fixed method | Hits | False terms | WER errors/words |
| --- | ---: | ---: | ---: |
| ASR | 12/49 | 1 | 106/344 |
| Frozen no-phone fusion | 31/49 | 3 | 73/344 |
| Frozen fusion + actual recognized phones | 31/49 | 3 | 73/344 |

All 22 accepted spans are exact orthographic restoration. **Zero acoustic changes
over the no-phone ablation**; these gains must not be called acoustic gains.
No negatives are present, so pilot negative rates are unmeasurable. Artifact:
`pilot-phones-frozen-ablation.json` with per-span decisions and phone-byte snapshots.

Failure cases: `JSON` was already a false ASR term; `setup class -> setup_class`
and `test function -> test_function` add two false terms, showing the finite phrase
guard's remaining generic-code ambiguity. `Claude`/`Rich` positives abstain without
independent semantic intent. Unrecognized identifiers, high ASR confidence,
unreliable alignment/phone coverage and exact homophones can prevent recovery.
No settings were changed after these fixed pilot/TEST results.

## Independence and remaining work

Controls TEST labels were kept out of selection, but the prior independent review
already exposed some TEST examples and aggregate metrics. These are **not wholly
blind held-out results**. Templates/voices/context definitions are synthetic;
repeated families and paired noise share requests, and caches are source-selected.
The clean tiny.en recordings lack WordHyp timing, so they cannot measure acoustic
fusion. The timed n-best paired subset lacks recognized controls phones.

Pilot ALL is exploratory, including original TEST labels; this worker did not select
parameters on pilot. Other workers already used pilot requests for development;
lead must exclude exact written/spoken pilot overlaps from future independent full
600-test reporting. This worker has not opened that full test repository. The runner
records DEV IDs/request hashes and rejects their overlap on subsequent TEST runs;
cross-worker/pilot overlap auditing remains a lead-owned concern.

Next: supply DEV controls recognized-phone caches paired with timed ASR, run the
predeclared 32-setting grid in a new DEV freeze, then independently report clean/noisy
holdout TermAcc/negative insertions/WER together. No new dependencies or shared-file
changes. Review tests remain read-only; lead owns their merge/xfail removal.

Validation: **120 passed** under both the CPU fallback and completed shared Python
environments, with own-worktree `PYTHONPATH`; scoped Ruff check/format and
`git diff --check` passed. Explicit-mode authored-phone smoke preserves the original
6/6 regression recovery. Its numbers are fixture wiring evidence, not accuracy.
