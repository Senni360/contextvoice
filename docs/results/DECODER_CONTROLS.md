# Decoder controls: frozen conservative replay

Measured 2026-10-12 by `decoder-controls`; offline acoustic-cache replay only.

The complete 56-clip clean DEV comparison demonstrates **no recognized-phone
gain**. Baseline Whisper, guarded no-phone fusion, guarded phone fusion, and both
app routes all recover **3/10 target terms**, introduce **0 false terms**, and
have **11/387 = 0.028424 WER**. Enabling the constrained LLM route produces the
same outputs: there are **zero admissible requests, zero model calls, and $0
spend**. This is a conservative abstention result, not measured LLM effectiveness.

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
record the revised runner hash separately; the frozen policy file and every
decoder/fusion policy source remain identical. No threshold retuning follows
that execution fix.

## DEV measurements and timing limits

- Positive clips: **3/10** terms, **0** false terms, **5/65 = 0.076923 WER**.
- Negative clips: **0** false terms on **46** clips, **6/322 = 0.018634 WER**.
- Both direct fusion routes and both actual-WAV app routes agree on **56/56**
  outputs. The LLM-enabled replay also has no failures or output mismatches.
- Deterministic replay p50: no-phone postprocess **0.433 ms**, phone postprocess
  **0.424 ms**, app no-phone **0.499 ms**, app phone **0.510 ms**. These tiny
  differences do not establish a speed improvement.
- Baseline ASR p50 **321.763 ms** is historical engine timing. Acoustic cache
  provenance retains the original ASR/phone wall timings separately.
  Postprocess and app numbers measure current replay, **not fresh acoustic or
  end-to-end latency**. No LLM network latency exists in this run.

## Outstanding coverage

At the inventory snapshot, the full 600-row `synth-coding` corpus has **420/420
DEV ASR cache entries**, **0/600 matching phone entries**, and **0/600 complete
ASR/phone pairs** with the frozen acoustic identities. Its 180 TEST rows have
no matching ASR cache at that snapshot. Thus full-corpus recognized-phone
accuracy is **not measured**. Coverage inventory uses audio identities and
model identities only, never target labels to choose rows.

New coding-controls TEST paired accuracy is **not measured yet**. The lead must
provide the complete positive-and-negative held-out acoustic cache with matching
pinned identities. The scorer rejects incomplete pairs, DEV/test ID or exact
audio overlap, model/context/policy-source drift, and TEST tuning.
`controls-dev-frozen-ready.json` publishes this handoff and the frozen identity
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
- `controls-dev-frozen-ready.json`: machine-readable handoff for the lead.
- `full-coding-cache-inventory.json`: 600-row frozen-identity coverage audit.
- `tune.log`, `tune-v2.log`, `dev-llm-app.log`, `dev-llm-app-v2.log`: initial
  runner errors and successful retries preserved; no failed result is a headline.

The decoder/app suite passes **179 offline tests**, including the final three
app wrapper/source-freeze regression tests; the controls tests pass **26/26**.
Scoped Ruff and `git diff --check` pass. Final verification will be repeated only
if held-out handoff or integration changes require it.

New dependencies: **none**. Shared-file requests: **none**. Paid calls only through
`llm.chat`, fixed **`tag="decoder-controls"`, `budget_usd=2`**, shared global
$20 guard. Recorded worker spend: **$0 / $2**. No main edits or pushes.

The original [DECODER_REAL_ROUND2.md](DECODER_REAL_ROUND2.md) remains immutable
evidence: phone LLM 3/10 versus no-phone LLM 4/10 on its pilot TEST, persistent
false terms, unsafe historical aliases, and the tiny all-negative phone subset
are retained without re-selection or reinterpretation as positive new evidence.

Reproduction commands are in [DECODER.md](../DECODER.md#controls-follow-up).
