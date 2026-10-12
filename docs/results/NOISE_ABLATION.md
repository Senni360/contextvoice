# Actual matched noise-ablation results — 2026-10-12

Measured by CPU posthoc replay of real existing ASR and recognized-phone caches.
There were **zero new ASR/phone calls, zero GPU jobs, zero paid calls and no new
dependencies**. This is synthetic controls robustness, with prior-reviewed TEST
examples; it is not a new blind holdout or a human-speech benchmark.

The audited corpus contains **250 WAVs / 125 distinct clean-noise pairs** from
`synthetic-Kokoro`, eight voices and 20 disjoint template families. DEV has
56 pairs / 112 clips; TEST has 69 pairs / 138 clips. There are 100 negative and
25 positive pairs. Noise is seeded white noise at **18 dB SNR**; clean SNR is null.
All WAV hashes and sibling metadata matched. Inputs are under
`D:/contextvoice-data`; outputs are under `D:/runs/noise-ablation`.

## Matched results

Each entry shows clean / noisy values. Positives use written canonical spelling;
negative insertion denominators count distinct negative utterances per condition.

| Cached engine and method | Matched pairs | Written WER clean / noise | Target hits clean / noise | Negatives with insertion clean / noise |
|---|---:|---:|---:|---:|
| Parakeet CPU plain | 125 | 43/855 = 5.029% / 43/855 = 5.029% | 0/25 / 0/25 | 0/100 / 0/100 |
| Parakeet CPU conservative aliases | 125 | 33/855 = 3.860% / 33/855 = 3.860% | 5/25 / 5/25 | 0/100 / 0/100 |
| Parakeet CPU real-phone fusion | 6 | 0/41 / 0/41 | undefined: no positives | 0/6 / 0/6 |
| Whisper turbo CPU: plain, aliases, fusion | 1 each | 0/7 / 0/7 | undefined: no positives | 0/1 / 0/1 |

On the **six-pair common cohort**, Parakeet plain, aliases and fusion all have
zero WER and zero false insertions. It spans six negative families and four
voices, three DEV and three TEST pairs. Fusion changed no outputs and accepted
no acoustic corrections. None of the 12 available fusion clips has a word below
the frozen ASR confidence gate. **238/250 fusion rows lack recognized phones**;
119 pairs are incomplete. This does not establish positive-term fusion robustness.
Whisper has **248/250 missing cached ASR rows** per method; its one negative pair
is a smoke measurement, not a full-engine comparison.

Aliases recover `AuthProvider` in all five positive examples in each condition.
They still miss `Claude`, `useState`, `Rich` and `ClickHouse` five times each per
condition (20/25 missed); plain ASR misses all five terms five times each (25/25).
The frozen policy deliberately retains ambiguous `use state` and `click house`.
No false project or garden terms occur in any successful row. Eleven of the
125 Parakeet pairs have different clean/noise hypotheses despite equal aggregate WER.

For the existing TEST subset only, plain WER is **36/468 (7.692%) clean** and
**34/468 (7.265%) noisy**. Aliases give **26/468 (5.556%)** and
**24/468 (5.128%)**, with 5/15 target hits and 0/54 negative insertions in each
condition. These TEST numbers did not select thresholds.

## Uncertainty and confidence changes

Paired utterance-group bootstrap, 2,000 draws, seed 20261012:

- Plain and aliases noise-minus-clean WER: **0.000 percentage points**, 95% CI
  **[-0.704, +0.600] pp**. Family bootstrap sensitivity: **[-0.790, +0.777] pp**.
- Target-accuracy and negative-insertion deltas: **0**, empirical CI **[0, 0]**.
  A degenerate observed bootstrap is not proof of zero future insertion risk.
- Mean per-clip duration-weighted ASR probability change: **-0.001606**, CI
  **[-0.004123, +0.000917]** over 125 pairs; engine probability is not calibrated.
- Six-pair recognized-phone probability change: **-0.000345**, CI
  **[-0.014664, +0.013825]**. Positive fusion accuracy has no denominator.

Optional phone-stream stability reports **9 edits / 150 clean recognized units
= 6.00% disagreement**, group CI **[2.90%, 9.15%]**. Clean recognized phones are
not ground truth; this uses neither reference G2P nor fabricated acoustic phones.

## Latency and coverage

Historical recognition times below are replayed from producer artifacts. Local
posthoc times are newly measured on CPU; they exclude reference scoring. Fresh
ASR, fresh phones and fresh end-to-end latency all have **n=0**.

| Stage | Classification | n | p50 ms | p95 ms |
|---|---|---:|---:|---:|
| Parakeet ASR | historical cached CPU recognition | 250 | 393.87 | 580.76 |
| Recognized phones | historical cached ONNX CPU recognition | 12 | 358.30 | 488.43 |
| Conservative aliases | fresh CPU posthoc, cached ASR input | 250 | 0.37 | 0.44 |
| Real-phone fusion | fresh CPU posthoc, cached ASR and phones | 12 | 0.53 | 1.47 |
| Whisper ASR | historical cached CPU recognition, tiny cohort | 2 | 22562.81 | 23254.67 |

The 32-trial DEV acoustic scan attempted 112 clips per trial but had only six
usable negative clips / three pairs, zero positive targets and zero low-confidence
words. It selected **no trial**, made **zero TEST pipeline calls**, and preserved
the frozen policy. Acoustic threshold calibration remains **pending**.

## Artifacts and provenance

- `D:/runs/noise-ablation/cache-audit.json`: dataset/ASR/phone pair coverage and
  waveform checks; the tiny CPU cache supplies 125 clean outputs and zero pairs.
- `parakeet-cpu-replay/{report.json,rows.jsonl}` and
  `whisper-cpu-replay/{report.json,rows.jsonl}`: row failures, misses/false terms,
  candidates, paired changes, source/voice/family/split/SNR strata, CIs and timing.
- `dev-acoustic-scan.json`: every DEV trial and pending calibration reason.
- `phone-stream-diagnostic.json`: real clean/noisy phone disagreement.

Parakeet source: `D:/contextvoice-data/runs/asr-gpu/cpu-parakeet-controls-retry.json`,
SHA256 `9362b4e9cf1098fb3108b51c6c717a24f48b4cc197c6684ac9f84921c94e2bad`.
Producer runtime: onnx-asr 0.12.0, ONNX Runtime 1.31.0, encoder/decoder
`CPUExecutionProvider`. The ASR artifact lacks producer waveform and model-weight
hashes; outputs are ID-linked to the verified corpus, with that weaker provenance
retained explicitly. Phone rows verify encoded-WAV hashes, model revision
`1bc86aec48933fdced56df9e16bc132152d208e8`, and model SHA256
`47a8eeaf32baa9de1310f387b23dc07d6f7c362d2b9d6bf87fad7ad2df84cafb`.

The frozen conservative configuration is from
`D:/contextvoice-data/runs/fusion-calibration/frozen-dev-v2.json`, SHA256
`184b8718b24e6f10bcc855c4cdb24f7a7ab40bef337087858b7e900af4cbf792`.
The actual fusion-calibration package was imported read-only from its worktree
(HEAD `7d791c0`); every source file hash is in each replay report. No unmerged
fusion/shared source files were edited. The policy and contexts were not retuned.

Validation: **14 offline tests passed**, Ruff check and format passed. No shared
file changes are requested beyond the already-pending conservative fusion merge.
GPU authorization was absent; fuller positive phone coverage, fresh fixed-setting
GPU measurements and informative acoustic DEV calibration remain pending.
