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

Awaiting a complete controls TEST marker with the same recognizer identities.
The runner rejects normalized written/spoken request, audio hash and ID overlap
with DEV, and requires unchanged frozen implementation and recognizer identities.
Previously exposed controls TEST and pilot examples remain diagnostics, **not
blind held-out evaluations**. Synthetic voices/templates/context and repeated
families limit generalization; clean/noisy pairs are correlated requests.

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

Offline scoped validation: **139 passed** with shared Python and worktree imports;
Ruff check/format passes. New tests cover immutable semantic fields, exact cache
coverage, digest tampering, independent unhinted cache contracts, DEV-only
selection/objective, overlap rejection, native sparse CTC timing, heard-first
semantic abstention, portable implementation fingerprints and positive fixture
wiring for a nonexact acoustic correction.
Authored fixture correction is unit evidence only, not measured model accuracy.
