# Decoder controls: frozen conservative replay

Measured 2026-10-12 by `decoder-controls`; offline acoustic-cache replay only.

The complete 56-clip clean DEV comparison demonstrates **no recognized-phone
gain**. Baseline Whisper, guarded no-phone fusion, guarded phone fusion, and both
app routes all recover **3/10 target terms**, introduce **0 false terms**, and
have **11/387 = 0.028424 WER**. Enabling the constrained LLM route produces the
same outputs: there are **zero admissible requests, zero model calls, and $0
spend**. This is a conservative abstention result, not measured LLM effectiveness.

The frozen **69-clip clean TEST** comparison also demonstrates **no phone gain**:
every route recovers **9/15** terms, introduces **0** false terms, and has
**14/468 = 0.029915 WER**. The available **64 coding DEV** acoustic pairs show
lexical formatting gains **23/115 → 74/115**, but false terms increase **5 → 7**;
phone and no-phone outputs remain identical. All three cohorts make zero LLM
calls. These are measured synthetic-audio cache replays, not fresh inference.

## Genuine paired evidence and split discipline

The lead/baseline handoff is
`D:/contextvoice-data/runs/baselines-real/controls-dev-acoustic-ready.json`.
Its complete clean DEV manifest is
`controls-dev-clean/coding-controls-project/manifest.jsonl`, and its source rows
are `controls-dev-gpu56/coding-controls-project--fusion.jsonl` under that run root.
The source contains **10 positive and 46 negative clips**, not an all-negative
subset. All audio is recorded synthetic Kokoro speech; no human-speech accuracy
claim is made. Control examples and earlier pilot TEST results have been inspected
in previous rounds; a later held-out split is not a wholly blind benchmark.

The importer reads `row.stages.asr.key` and `row.stages.phones.key`, never the
old unsafe source fusion `hypothesis`. It verifies every encoded-WAV SHA-256,
StageCache schema 1, exact filename/key-input digest, canonical payload digest,
null ASR/phone context, native ASR word timings, recognized wav2vec2 provenance,
historical latency, and pinned model/options/device/backend/implementation
identity. Word and phone probabilities use **`prob`**, not `confidence`.
Scoring rechecks original envelope hashes and payloads against imported pairs.
No reference-derived phones, generated phone substitutes, acoustic models,
downloads, installs, sync, or GPU jobs enter this experiment.

ASR is the baseline worker's CUDA `large-v3-turbo`, beam 5. Phones are its native
CUDA/PyTorch wav2vec2-espeak recognition. Those historical jobs belong to the
baseline worker; this worker performs CPU postprocessing only.

TEST source: `controls-test-acoustic-ready.json`, manifest
`controls-test-clean/coding-controls-project/manifest.jsonl`, and
`controls-test-gpu69-acoustics/coding-controls-project--acoustics.jsonl` under
the baseline run root. All **69/69** pairs pass the same independent cache
checks and pinned DEV acoustic identities. This is the complete **clean** TEST
split, not the noisy companion clips. Its 15 positives and 54 negatives include
30 ordinary negatives and 24 near-homophone negatives.

## Frozen policy and matched semantics

The 54-point DEV grid varies coverage 0.50/0.15/0.05, phone distance
0.20/0.30/0.40, maximum ASR confidence 0.65/1.0, and replacement score
0.82/0.72/0.60. The objective is phone-only target hits minus twice false terms,
then fewer word errors. First-max ties favor the listed stricter settings.
LLM outputs and pilot TEST observations do not select the policy.

The grid selects the production conservative defaults: coverage **0.50**,
distance **0.20**, maximum ASR confidence **0.65**, replacement score **0.82**,
candidate score **0.72**, phone confidence **0.55**, and acoustic gain **0.04**.
DEV freezing completed before any new TEST acoustic request or evaluation.

Both routes use the same context, term weights, fusion configuration, candidate
limits, conservative mode, and orthographic-only semantic allowlist. Semantic
aliases and the ambiguous spoken forms `use state` / `click house` cannot become
accepted merely because a model prefers them. Phones provide candidate/evidence
gates, not identifier intent. Already accepted conservative formatting remains
accepted on LLM abstention. This additional opt-in research restriction does not
change the production decoder defaults or retroactively rewrite prior results.

Frozen scalar settings, decoder/fusion source hashes, acoustic identities,
context hashes, DEV IDs/audio hashes, and full grid summaries are retained in
`D:/contextvoice-data/runs/decoder-controls/controls-frozen.json`, SHA-256
**`c963355900b6346af4f159c252bb9572432eff699d8685a875606c865aed77f8`**.
The app LLM wrapper later needed its argument name changed to `ctx`. Reports
record the revised runner hash separately. Windows path separators and Git's
CRLF/LF checkout conversion are handled explicitly in source checks; actual
policy edits still fail closed. No threshold retuning follows these runner fixes.

After the independent review's R8/R9 safety fixes, **unchanged DEV thresholds**
were rebound to reviewed source in `controls-frozen-r8-r9.json`, SHA-256
**`6ab66c009aa62881b3c8d121e2e547f74dd8eebe306e09b410005ccceffebcf2`**.
The parent freeze is immutable. Rebinding requires identical complete DEV
inputs/model/context/identities and allows only the reviewed `spans.py` source
change. It copies scalar settings and historical grid evidence without rerunning
the grid. The DEV confirmation reproduces the original outputs. TEST was then
scored once with that active frozen policy; no TEST-driven selection occurred.

## R8/R9 boundary safety

Independent review fixtures reproduced negation deletion (`not use state` →
`useState`, phone distance 0.2727) and internal semicolon deletion
(`"use; state"` → `"useState"`). Safety commit **`82cb330`** checks lexical
negation counts and interior punctuation/line-break sequence before admitting
generated or supplied heard-first candidates. Phone distance cannot bypass
those checks. Unsafe candidates abstain; a separately bounded safe span can
still restore `not "useState"!`. Already accepted incoming fusion order remains
unchanged, preserving the established decoder contract.

All **43** read-only independent review cases pass with `--runxfail`, including
R8/R9 and the 41 previously passing cases. No reviewer markers/files were edited.
These injected-phone tests establish boundary behavior, not acoustic accuracy.
The lexical negation guard covers the documented English tokens and `n't`
contractions; it is not exhaustive multilingual semantic protection.

## DEV measurements and timing limits

- Positive clips: **3/10** terms, **0** false terms, **5/65 = 0.076923 WER**.
- Negative clips: **0** false terms on **46** clips, **6/322 = 0.018634 WER**.
- Both direct fusion routes and both actual-WAV app routes agree on **56/56**
  outputs. The LLM-enabled replay also has no failures or output mismatches.
- Reviewed-source replay p50: no-phone postprocess **0.424 ms**, phone postprocess
  **0.416 ms**, app no-phone **0.552 ms**, app phone **0.564 ms**. These tiny
  differences do not establish a speed improvement.
- Baseline ASR p50 **321.763 ms** is historical engine timing. Acoustic cache
  provenance retains the original ASR/phone wall timings separately.
  Postprocess and app numbers measure current replay, **not fresh acoustic or
  end-to-end latency**. No LLM network latency exists in this run.

## Frozen held-out comparison and coding diagnostic

On the 69 clean TEST clips, baseline, both guarded fusion routes, both
LLM-enabled routes, and both app routes have identical predictions:

- Positive: **9/15** targets, **0** false terms, **13/90 = 0.144444 WER**.
- Negative: **0/54** clips with false terms, **1/378 = 0.002646 WER**.
- Ordinary negative subgroup: **0** false terms on **30** clips.
- Near-homophone negative subgroup: **0** false terms on **24** clips.
- Current no-phone/phone postprocess p50: **0.478 / 0.455 ms**. App p50:
  **0.622 / 0.637 ms**. Historical ASR/phone p50: **319.124 / 656.218 ms**.
- **69/69** app/direct comparisons match; all failure lists are empty; zero
  admissible LLM requests. No measured phone recall or LLM-selection improvement.

The baseline's `coding-dev64-acoustic-ready.json` supplies a source-selected
64-row DEV manifest and `coding-dev64-gpu-acoustics/synth-coding--acoustics.jsonl`.
All **64/64** pairs have the same frozen acoustic identities. The original
scalar policy is transferred unchanged to the corpus's independent contexts
with `--context-transfer`, explicitly a **DEV-only** diagnostic, not retuning or
full-corpus held-out accuracy. Every row has targets; it has no negative clips.

Baseline: **23/115 = 0.2000** targets, **5** false terms,
**250/599 = 0.417362 WER**. Both guarded routes: **74/115 = 0.643478** targets,
**7** false terms (**0.109375/clip**), **178/599 = 0.297162 WER**. Formatting
changes 42 rows; phone-versus-no-phone differences are **0/64**. Both app routes
match their direct predictions. All LLM routes abstain without a model call.
These positive gains and added false terms are lexical, not an acoustic win or
broad false-alarm safety. No threshold was selected from this diagnostic.

## Coverage limits

The initial inventory had zero full-coding phone pairs. After the handoff, the
600-row `synth-coding` corpus has **420/420 DEV ASR entries** and **64/600
complete frozen-identity ASR/phone pairs**, all DEV. Its 180 TEST rows still have
**0** matching ASR or phone entries at that snapshot. Thus full-corpus/held-out
coding recognized-phone accuracy is **not measured**. The available 64 pairs
were all evaluated, rather than choosing successful rows. Inventory uses audio identities and
model identities only, never target labels to choose rows.

No noisy coding-control phone comparison or human audio was measured. The
scorer rejects incomplete pairs, DEV/test ID or exact
audio overlap, model/context/policy-source drift, and TEST tuning.
`controls-dev-frozen-r8-r9-ready.json` publishes the active frozen identity
digests. Actual GPU work remains unauthorized until the lead creates
`D:/contextvoice-data/runs/decoder-controls/gpu-authorized.json`; the current
replay tools contain no acoustic/GPU execution path.

## Artifacts and verification

All artifacts below stay under `D:/contextvoice-data/runs/decoder-controls/`:

- `controls-dev-pairs.jsonl` and `controls-dev-pairs.audit.json`: 56/56 validated
  real acoustic pairs; no missing/invalid rows.
- `controls-dev-deterministic.json`: calibration and both app routes.
- `controls-dev-llm-app.json`: frozen LLM-enabled replay, zero model calls.
- `controls-frozen.json`: immutable DEV-selected policy and grid.
- `controls-frozen-r8-r9.json`: active reviewed-source freeze, identical scalars.
- `controls-dev-r8-r9-llm-app.json`: reviewed-source DEV confirmation.
- `controls-test-pairs.jsonl`, `controls-test-r8-r9-llm-app.json`: all 69 clean
  held-out pairs and predictions.
- `coding-dev64-pairs.jsonl`, `coding-dev64-r8-r9-llm-app.json`: all 64 available
  source-selected coding DEV pairs and frozen transfer diagnostic.
- `controls-dev-frozen-r8-r9-ready.json`: active machine-readable handoff.
- `full-coding-cache-inventory-after-handoff.json`: current 600-row coverage.
- `tune.log`, `tune-v2.log`, `dev-llm-app.log`, `dev-llm-app-v2.log`: initial
  runner errors and successful retries preserved; no failed result is a headline.

Controls-specific tests pass **31/31**, including source integrity, Windows
paths, line endings, DEV-only rebind/transfer and TEST access rejection.
Boundary tests and the independent review pass. Final combined offline
decoder/app/review count is recorded after final rebase. Scoped Ruff and
`git diff --check` pass.

New dependencies: **none**. Shared-file requests: **none**. Paid calls only through
`llm.chat`, fixed **`tag="decoder-controls"`, `budget_usd=2`**, shared global
$20 guard. Recorded worker spend: **$0 / $2**. No main edits or pushes.

The original [DECODER_REAL_ROUND2.md](DECODER_REAL_ROUND2.md) remains immutable
evidence: phone LLM 3/10 versus no-phone LLM 4/10 on its pilot TEST, persistent
false terms, unsafe historical aliases, and the tiny all-negative phone subset
are retained without re-selection or reinterpretation as positive new evidence.

Reproduction commands are in [DECODER.md](../DECODER.md#controls-follow-up).
