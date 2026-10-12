# Acoustic-only DEV replay with locked semantic policy

Measured 2026-10-12, CPU cache analysis, $0, no LLM, ASR, GPU or network jobs.
This supplements `FUSION_CALIBRATION.md`; that original report and its frozen
artifacts are preserved. Production `FusionConfig` defaults are unchanged.

## Data and provenance

Complete readiness marker:
`D:/contextvoice-data/runs/baselines-real/controls-dev-acoustic-ready.json`.
Dataset: `runs/baselines-real/controls-dev-clean/coding-controls-project/`,
manifest `manifest.jsonl`; recordings:
`runs/baselines-real/controls-dev-gpu56/coding-controls-project--fusion.jsonl`.
These paths and all artifact paths below are relative to `D:/contextvoice-data/`.

All **56 clean DEV recordings** are present: **10 positive utterances/targets and
46 negatives**. All 56 have matching actual WAV SHA-256, independently authored
project context, native timed unhinted Whisper large-v3-turbo words and recognized
wav2vec2-espeak phones. All word labels align with the base ASR text and word/phone
intervals are finite, positive, within audio and valid for confidence checks.
Phone model is the local pinned
`facebook/wav2vec2-xlsr-53-espeak-cv-ft` snapshot
`2c733782da5604684829819a5eb744c193fe9398`, torch/CUDA upstream inference.
This worker only reads those completed caches on CPU.

`scripts/fusion_acoustic.py` validates StageCache schema, content-addressed key,
payload digest, audio identity, null ASR/phone hint context, model provenance,
single recognizer identity and exact manifest coverage. Base ASR comes from
`cache/baselines/asr/{stages.asr.key}.json`; the old fusion `hypothesis` is ignored.
Phones come from `cache/baselines/phones/{stages.phones.key}.json`.
Model/code/dependency identities and cache bytes are retained in immutable
snapshots. Audio remains in the source dataset with identity hashes.

## Selection and chronology

The original 32-setting DEV grid was evaluated first. No low-confidence span
passed its minimum 0.50 phone coverage. Preserved initial artifacts:
`runs/fusion-acoustic/controls-dev-v1.json`, `frozen-dev-v1.json`.
No TEST or pilot source was opened for this follow-up at this stage.

User-directed expansion on DEV added coverage **0.05, 0.15, 0.30**, retaining
0.50/0.75, for **80 configurations**. Other varied acoustic thresholds are ASR
confidence 0.65/0.45, phone distance 0.20/0.10, replacement score 0.82/0.88 and
minimum acoustic gain 0.04/0.08. Semantic and search fields are locked to the
original default conservative policy, including `use state`/`click house` veto,
heard-first abstention and explicit-only identifier dictation.

Recorded CTC spikes are never stretched. Native chronological word windows,
midpoint phone membership, duration-weighted confidence, minimum phone count,
per-word local coverage, lexical similarity, relative acoustic improvement and
candidate margin checks remain in force. Local G2P only compares candidate/heard
pronunciations to recorded phones; it never substitutes for acoustic recognition.

DEV objective: maximize recovered target hits minus twice added false terms,
both relative to no-phone fusion; then minimize word errors. Exact ties favor
original strict defaults. If all acoustic trials lose to no-phone, use no-phone.
This is a research selection rule; it does not alter production defaults.

Parameter freeze: `runs/fusion-acoustic/frozen-dev-v2.json`, saved
**2026-10-12 16:42:26.544490 UTC**, before this worker's TEST phone replay.
SHA-256: `66b1cd250d1f037fa7050da8a7488976f5946d000ad89e3ccd350ccebbe79943`.
Release freeze: `runs/fusion-acoustic/frozen-dev-v3.json`, saved
**2026-10-12 16:46:32.370006 UTC** before this worker's TEST phone replay,
SHA-256 `7fadf5c98262ea1aef87524b475bf5256cf4373fb114922a639d7c350b6e6d77`.
The same DEV grid was repeated with identical results solely after normalizing
source fingerprints for Git's Windows CRLF/LF checkout conversion. No policy or
inference threshold changed. All earlier artifacts remain preserved.
Parent semantic freeze SHA-256:
`184b8718b24e6f10bcc855c4cdb24f7a7ab40bef337087858b7e900af4cbf792`.
Selected trial 0 is the **original strict default**: all 80 plain outputs tie.
The grid was evaluated; threshold sensitivity and improved efficacy were **not
observed**. This does not establish calibrated acoustic probabilities/thresholds.

## Measured DEV results

Release report: `runs/fusion-acoustic/controls-dev-v3.json` (v2 identical).
ASR, no-phone fusion and frozen phone fusion each yield **3/10 target hits,
0 false terms, 0/46 negative insertions, 11/387 word errors (2.84% WER)**.
There are **zero accepted acoustic spans and zero phone-only changed utterances**,
for both positive and negative comparisons. There are also zero orthographic
plain-text changes on these particular cached DEV outputs.

There are 1,394 timed windows, of which 24 pass ASR confidence <=0.65. Local phone
evidence eligibility at each coverage level, retaining all other checks:

- 0.50/0.75: 0 supported windows; 0 positive and 0 negative utterances.
- 0.30: 2 supported windows; 0 positive and 2 negative utterances.
- 0.15: 19 supported windows; 4 positive and 12 negative utterances.
- 0.05: 23 supported windows; 5 positive and 14 negative utterances.

These counts describe windows in clips, not validated identifier corrections.
All ten DEV positive targets are five `Claude` and five `Rich` occurrences.
Three `Rich` targets are already correct; the remaining seven `Cloud`/`rich`
occurrences are exact semantic aliases, so the locked guard correctly keeps the
heard form first. There are **no DEV structural/nonexact identifier recovery
targets** in this controls split. Complete positive/negative cache coverage therefore
measures safety and evidence eligibility but cannot establish an effective threshold
for structural acoustic recovery. Future selection needs independent nonpilot DEV
examples of that error type paired with recorded phones.
The expanded coverage settings produce **zero phonetic candidate suggestions**
under remaining gates on these data; lowering coverage alone therefore cannot
demonstrate an acoustic gain. Additional DEV-only inspection is saved in
`runs/fusion-acoustic/dev-coverage-suggestions.json`; no thresholds were changed
in response. The original pilot's 31/49 vs 31/49 phone/no-phone result remains
an exploratory **zero-acoustic-gain** result, not independent calibration evidence.

## Frozen TEST diagnostic

The complete 69-clean marker is
`runs/baselines-real/controls-test-acoustic-ready.json`; joined ASR/phone cache
source is `runs/baselines-real/controls-test-gpu69-acoustics/coding-controls-project--acoustics.jsonl`.
The exporter records actual acoustic caches without running the earlier unsafe
fusion. `fusion_acoustic_cohort.py --phase controls-test` adapts this source schema
while verifying the original v3 frozen core implementation and producer identity
exactly; the original controls runner/modules remain unchanged.
Report: `runs/fusion-acoustic/controls-test-frozen-v3.json`.
All three methods yield **9/15 targets, 0 false terms, 0/54 negative insertions,
14/468 word errors (2.99% WER)**. **Zero acoustic and zero formatting changes**.
Normalized written/spoken request, audio hash and ID overlap with DEV were rejected;
this source passed those checks and unchanged producer/core identity checks.
Previously exposed controls TEST and pilot examples remain diagnostics, **not
blind held-out evaluations**. Synthetic voices/templates/context and repeated
families limit generalization; clean/noisy pairs are correlated requests.

## Separate coding DEV protocol

The original controls freeze remains independent. A new nonpilot coding cohort is
indexed by `runs/baselines-real/coding-dev64-acoustic-ready.json`; its immutable
selection `runs/baselines-real/coding-dev64/synth-coding/cohort-policy.json` uses
**seed 42**, round-robin context/speaker buckets and SHA256(seed,id) order within
buckets, spanning **7 repos and 8 voices**. This worker checks all 30 pilot written
OR spoken request hashes, including rows originally labelled TEST; pilot itself
is never replayed or used for threshold selection in this follow-up.

`scripts/fusion_acoustic_cohort.py` compares ASR, guarded no-phone aliases and phone
fusion using each recording's identical context/vocabulary. All original **46
controls DEV negatives** constrain selection: no additional false terms, negative
insertions or word errors relative to either their ASR or no-phone control. Among
passing trials, the same 80-setting acoustic-only grid maximizes recovered target
hits minus twice additional false terms versus aliases, then minimizes WER; strict
defaults win ties. Per-cohort producer identities remain explicit; no independent
sample count is inferred from overlapping voices/templates.

The coding report separates acoustic target gain from no-phone format restoration,
and provides conditional TermAcc for exactly the target vocabulary available in
the matched context. TEST requires the new coding DEV freeze, identical producer,
the same context mode, exact pre-frozen context files and no DEV/pilot request,
ID or audio overlap. Context/vocabulary matching is per method on each recording;
the seven DEV repositories and three TEST repositories are deliberately disjoint.
Separate coding freeze: `runs/fusion-acoustic/frozen-coding-dev-v1.json`,
**2026-10-12 17:02:56.251616 UTC**, before the new full coding TEST phone run.
SHA-256 `e8edf8d1f9d1c3f4fecc8d3fcb6f0856e3b8085b5e83da4b0b4a82e91a7732e8`.
Report: `runs/fusion-acoustic/coding-dev64-constrained-v1.json`.
Catalog release: `runs/fusion-acoustic/frozen-coding-dev-v2.json`,
**2026-10-12 17:11:39.843180 UTC**, SHA-256
`fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8`.
The numerical freeze remains 17:02:56 UTC; no threshold, semantic policy or
producer setting was changed or reselected. The release corrects the reader's
overstrict DEV-context-ID requirement by pinning all ten existing context files
against the upstream source freeze **15:38:35.250127 UTC**, SHA-256
`f3ed0778fe5bb67e2b2740cbdf0afb9ef0468f208d03a8d45d22ad880c94754e`.
DEV context hashes were checked; unseen TEST repositories require matching
catalog hashes. Receipt: `runs/fusion-acoustic/coding-vocabulary-release-v2.json`.
No TEST requests, references, audio or predictions entered this catalog release.
All **80 configurations tie**, with trial 0/original strict defaults retained.
All trials pass the original negative constraints; threshold sensitivity remains
unobserved.

The **64 unique coding requests** contain 115 targets. ASR yields **23/115 hits,
5 false terms, 250/599 word errors (41.74%)**. No-phone aliases and phone fusion
both yield **74/115 hits, 7 false terms, 178/599 word errors (29.72%)**.
All 115 targets are in the matched vocabulary, so conditional results have the
same denominator. The **51 additional hits are format restoration**;
**zero acoustic target gain, accepted acoustic spans or phone-only transcript
changes**. The two additional false terms from formatting are retained in results.
The original 46 negative controls yield **0 false terms, 0/46 insertions,
6/322 word errors (1.86%)** under all methods. These cohorts are reported separately.

Coding local evidence supports 2 windows in 2 clips at coverage 0.50, 0 at 0.75,
23 in 15 clips at 0.30, 101 in 35 clips at 0.15 and 133 in 42 clips at 0.05.
Increased evidence eligibility again does not imply actual corrections. Contexts
are synthetic benchmark stand-ins with complete target vocabulary; this matched
ablation does not establish performance with incomplete production contexts.
## Frozen coding TEST: 171 unseen-repository clips

Complete source marker: `runs/baselines-real/coding-heldout171-acoustic-ready.json`.
Report: `runs/fusion-acoustic/coding-heldout171-frozen-v2.json`, bound to the v2
catalog release SHA above. **171 unique requests**, eight synthetic voices, three
repositories absent from DEV: `repo-click`, `repo-pytest`, `repo-rich`.
All **234 targets** are present in each matched context; conditional TermAcc
therefore has the same denominator as ordinary target accuracy.

ASR: **22/234 hits (9.40%), 8 false terms, 815/1603 word errors (50.84%)**.
No-phone aliases and frozen phone fusion: **129/234 hits (55.13%), 18 false terms,
636/1603 word errors (39.68%)**. All **107 additional target hits are format
restoration**, with 95 changed utterances relative to ASR; the false-term count
increases by 10. There are **zero acoustic target recoveries, accepted acoustic
spans or phone-only transcript changes**. TEST performs no grid selection; its
`trials_dev_only` is empty and strict defaults remain frozen.

All actual audio/cache hashes, pinned ASR/phone producer identities, original
context-catalog hashes and DEV/ALL30-pilot ID/audio/normalized written-OR-spoken
overlap checks passed. Earliest/latest recognized-phone creation timestamps are
**17:13:55.801899 / 17:24:52.695105 UTC**, both after the numeric freeze at 17:02:56
and catalog release at 17:11:39. No settings changed following TEST results.

All 171 coding TEST clips are positive; negative insertion rate is **unmeasurable
on this cohort**. The separately reported exposed controls TEST diagnostic retains
0/54 negative insertions and must not be pooled as additional independent coding
holdout samples. At selected coverage 0.50 only one coding TEST window passes local
evidence gates. The predeclared 0.15 diagnostic coverage probe supports 491 windows
in 127 clips; that describes eligibility, not measured corrections at 0.15.

False-term examples include generic `test_function`, `Test`, `test_three` and
already false ASR `JSON`/`Console`. The finite semantic guard does not eliminate
every generic code-shaped ambiguity. These synthetic stand-in contexts and eight
reused TTS voices do not establish accuracy or insertion safety on human speech or
incomplete production contexts. The experiment supports **zero observed acoustic
increment**, not a calibrated acoustic-recovery claim.

## Reproduction and validation

Set `PYTHONPATH=<worktree>/src`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and use
`D:/contextvoice-data/venv/Scripts/python.exe`. No new dependencies or shared-file
requests. Choose new output/freeze paths because the runner never overwrites them.

```powershell
python scripts/fusion_acoustic.py --phase dev `
  --ready D:/contextvoice-data/runs/baselines-real/controls-dev-acoustic-ready.json `
  --parent-frozen D:/contextvoice-data/runs/fusion-calibration/frozen-dev-v2.json `
  --frozen D:/contextvoice-data/runs/fusion-acoustic/frozen-dev-reproduction.json `
  --output D:/contextvoice-data/runs/fusion-acoustic/controls-dev-reproduction.json
```

For the separate coding protocol, use `scripts/fusion_acoustic_cohort.py --phase dev`
with `--ready .../baselines-real/coding-dev64-acoustic-ready.json`,
`--controls-ready .../baselines-real/controls-dev-acoustic-ready.json`,
`--controls-frozen .../fusion-acoustic/frozen-dev-v3.json`,
`--exclude-pilot-manifest D:/contextvoice-data/datasets/synth-coding-pilot/manifest.jsonl`
and new `--frozen`/`--output` paths under `D:/contextvoice-data/runs/fusion-acoustic/`.
For coding TEST use `--phase test`, its completed 171-row marker and the coding
freeze. `--phase controls-test` uses the original controls freeze, preserving its
independent diagnostic rather than the coding configuration.

Offline scoped validation: **146 passed** with shared Python and worktree imports;
Ruff check/format passes. New tests cover immutable semantic fields, exact cache
coverage, digest tampering, independent unhinted cache contracts, DEV-only
selection/objective, overlap rejection, native sparse CTC timing, heard-first
semantic abstention, portable implementation fingerprints and positive fixture
wiring for a nonexact acoustic correction.
Authored fixture correction is unit evidence only, not measured model accuracy.
