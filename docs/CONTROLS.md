# Coding and dictation controls

This offline corpus tests whether project context inserts identifiers into ordinary
dictation. It contains 125 distinct utterances: 60 ordinary/coding negatives,
40 near-homophone negatives, and 25 separate canonical-written-term positives.
Every utterance has clean and seeded 18 dB white-noise versions: 250 WAVs total.
All 100 negative utterances have a clean version and `target_terms=[]`.

Negatives intentionally say ordinary **cloud, clause, rich, click, use state,
provider** while context advertises `Claude`, `Clause`, `Rich`, `ClickHouse`,
`useState`, `Provider`, `AuthProvider`, and other plausible project terms.
Written identifiers occur only in positive references; their spoken references
use the declared pronunciation. Definitions are deterministic templates, with
eight American/British Kokoro voices and three speeds. There are no LLM calls.

## Build and immediate handoff

Use the CPU fallback environment while the shared CUDA environment is installing:

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\data-controls\src'
$env:UV_CACHE_DIR = 'D:\contextvoice-data\venv-cache'
$env:UV_LINK_MODE = 'copy'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/data_controls_build.py --limit 20
# Same command without --limit finishes the corpus and verifies cached WAV hashes.
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/data_controls_build.py
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/data_controls_validate.py
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe -m pytest tests/data_controls -q
```

Defaults: dataset `D:\contextvoice-data\datasets\coding-controls`, progress
`D:\contextvoice-data\runs\data-controls\progress.md`, downloaded assets
`D:\contextvoice-data\models\kokoro\{kokoro-v1.0.onnx,voices-v1.0.bin}`.
The builder uses `Kokoro.from_session` with an explicit `CPUExecutionProvider`
session, sequential execution, at most two intra-op threads, one inter-op thread,
and spinning disabled. It does not download, call a paid service, or use CUDA.
Missing local assets/packages are explicit errors; this installation has Kokoro,
so the first-20 SAPI contingency was unnecessary.

The manifest is published after each verified clip. Partial output is immediately
usable. `summary.json` records actual counts, duration, voices, splits and status;
`provenance.json` records model/voice SHA256, library versions and definitions.
Output has exactly nine manifest fields from ARCHITECTURE.md. Group IDs, family,
category, condition, duration and audio hash are in `metadata.jsonl`, not extra
manifest columns. All audio is mono PCM16 WAV at 16 kHz. Resume rejects changed
definitions, engine provenance, or recorded WAV hashes; a dataset file lock
prevents concurrent builders. Use a new root for a new corpus version.

## Context ablations and split discipline

`manifest.{none,unrelated,project,homophones}.jsonl` reuse the same IDs, WAVs,
references and splits. Only `context_id` changes. Empty context is an empty bundle;
unrelated context describes a fictional garden; project context uses uniform
term weights; homophone context raises confusable weights to 3.0 and reduces
other project weights to 0.25. Context snippets and summaries come exclusively
from fixed fictional corpus definitions. References are never copied into them.

Evaluation-compatible `contexts/*.json` serialize weighted Term objects under
`terms`, as required by the shared ContextBundle parser. `context_catalog.json`
additionally exposes these entries as `weightedTerms` for external consumers.
Never point the shared strict context parser at that catalog.

Twenty template families are assigned wholly to dev or test **before** voice,
lexical variation, clean/noise or context expansion. A group ID links both noise
conditions and all four ablations. Tune only on dev; evaluate once on held-out
test families. Splitting by clip, voice or ablation would leak family templates.

## Quantifying false insertion

Run an ASR/decoding pipeline over all four manifests using the shared eval runner.
An actual GPU decoding run belongs to the ASR worker's authorized lane. Capture
each hypothesis as exactly:

```json
{"id":"controls-v1-weather-00-clean","ablation":"none","hypothesis":"The small cloud moved across the sky."}
```

Then score complete paired outputs, optionally on test only:

```powershell
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/data_controls_score.py D:\contextvoice-data\runs\data-controls\predictions.jsonl --split test
```

`score_predictions(root, predictions, split=..., condition=...)` rejects unknown, duplicate or
missing pairs. It measures negatives' distinct inserted terms per clip and
fraction with any insertion, positive target accuracy, micro WER, strata by
category/noise/split, and paired false-alarm deltas relative to empty context.
All ablations are scored against the **same** fixed project+garden inventory.
This matters: shared eval TermFA considers only the active context, which makes
empty-context false alarms zero by definition and is unsuitable for this paired
comparison. Clean/noisy siblings are correlated; the report retains group IDs
and per-group deltas rather than treating 250 clips as 250 independent speakers.

`scripts/data_controls_evaluate.py` optionally runs a real local faster-whisper
CPU baseline. It requires a complete local model directory (no remote ID), uses
int8, two CPU threads, one worker, beam size five, temperature zero, no VAD, and
no previous-text conditioning. It captures actual hypotheses, per-clip decoding
latencies, model hash and package versions before invoking the paired scorer.
`--condition clean` restricts measurement to the 125 distinct clean utterances;
`--split test` restricts it to 69 held-out clean utterances when combined with
that condition. These fixed choices precede measurement; no test-family tuning.

```powershell
$env:HF_HUB_OFFLINE = '1'
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/data_controls_evaluate.py --model D:\contextvoice-data\models\faster-whisper\models--Systran--faster-whisper-tiny.en\snapshots\0d3d19a32d3338f10357c0889762bd8d64bbdeba --condition clean
```

Builder generation and scorer unit tests do not measure ASR quality. Do not
report injected test hypotheses, reference echoes, or intended counts as decoding
results. Actual generated counts/durations are in the dataset summary; false
insertion remains unmeasured until real pipeline predictions are supplied. The
CPU baseline writes `runs/data-controls/whisper-tiny-cpu/paired-report.json` and
`predictions.jsonl`; its progress is durable in `progress.json` in that directory.

## Verified generated assets (2026-10-12)

`scripts/data_controls_validate.py` checked **250 WAVs and 1,000 paired manifest
rows**, totaling **605.78725 seconds** and **19,396,192 audio bytes**. There are
125 clean and 125 noisy clips: 120 ordinary negative clips, 80 near-homophone
negative clips and 50 positive clips. There are exactly **100 clean negatives**.
The 20 disjoint families produce 112 dev and 138 test clips. All eight voices
are represented, with 30 or 32 clips per voice. The first usable handoff was
20 negative clips (10 pairs), totaling 46.59225 seconds, before full generation.
These are asset-validation measurements, not ASR accuracy results.

## Measured clean CPU baseline (2026-10-12)

Whisper **tiny.en**, faster-whisper **1.2.1**, CTranslate2 **4.8.2**, CPU int8,
two threads, and the fixed settings above decoded **500 actual outputs**: all
125 clean clips under all four context conditions. Scoring uses the fixed
16-term project+garden inventory in every condition. No parameters were tuned
after inspecting held-out test results. Model SHA256:
`1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a`.

Across all 100 distinct clean negatives and 25 positives:

- Empty context: **0/100** negatives had an insertion, **0.00** false terms per
  negative clip; positive TermAcc **3/25 (12%)**; overall WER **6.667%**.
- Unrelated context: **0/100**, **0.00** false terms per negative clip;
  TermAcc **1/25 (4%)**; WER **8.070%**. Five garden-term false alarms occurred
  on positive clips, outside the negative false-insertion denominator.
- Project context: **38/100 (38%)**, **0.38** false terms per negative clip;
  TermAcc **21/25 (84%)**; WER **8.772%**.
- Homophone-heavy context: **36/100 (36%)**, **0.36** false terms per negative
  clip; TermAcc **21/25 (84%)**; WER **8.889%**.

The held-out **test** subset is 69 clean clips: 54 negatives and 15 positives.
Empty and unrelated context each inserted a term in **0/54** negatives and
recognized **0/15** canonical positive terms. Project context inserted terms
in **17/54 (31.481%)** negatives and recognized **15/15 (100%)** positive terms.
Homophone-heavy context inserted terms in **19/54 (35.185%)** negatives and
recognized **15/15 (100%)** positives. Project-context negative false alarms
across both splits were `useState` (17), `Rich` (11), `ClickHouse` (7), `Clause`
(2), and `Provider` (1). Here each affected negative had one inserted term;
the scorer also supports multiple distinct inserted terms per clip.

Decoding took **400.569 seconds** for **1,211.5745 seconds** of repeatedly decoded
audio (duration-weighted decode RTF **0.331**); whole-loop wall time was
**411.777 seconds**. These timings include concurrent CPU work and exclude
model initialization. Spend **$0**, no GPU. Full hypotheses, pairing, strata,
latencies and model provenance are in
`D:\contextvoice-data\runs\data-controls\whisper-tiny-cpu\paired-report.json`;
held-out results are in the adjacent `test-paired-report.json`. Generated noisy
clips remain **unmeasured**. These rates describe this synthetic corpus and
tiny CPU baseline, not Whisper turbo, Parakeet, fusion, resolver or human speech.

## Provenance and limits

Source is `synthetic-Kokoro`, generated locally from original template text.
Template text and dataset metadata are dedicated under CC0-1.0. Kokoro weights
are [Apache-2.0](https://huggingface.co/hexgrad/Kokoro-82M); the local ONNX/voice
format follows the [Kokoro model-files release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0).
The [kokoro-onnx runtime](https://github.com/thewh1teagle/kokoro-onnx/blob/main/LICENSE)
is MIT. Retain the upstream model card for training-data acknowledgements.
The provenance records exact local asset hashes rather than claiming a fetched
revision. No real speech was recorded, and generated-audio rights are not
established by applying the weight license to the output.

TTS is not human dictation. Synthetic voices, regular pronunciation, and white
noise do not represent human disfluency, microphones, rooms or accents broadly.
Exact pronunciation ambiguity is intentional; written-form positives differ in
the speaker's intended meaning even when ordinary-word acoustics are identical.
Waveform reproduction requires the recorded model/package/runtime versions;
cross-platform numerical differences are possible. This corpus isolates context
pressure and cannot establish real-world production accuracy by itself.
