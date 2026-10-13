# Sprint 2 wildcard research

Worker: `w/s2-x-wildcard`; worktree `C:/Users/senni/contextvoice-wt/s2-x-wildcard`.
Run artifacts: `D:/contextvoice-data/runs/s2-x-wildcard`.

This document will be finalized after the frozen TEST evaluations. Work stays on
this branch; no merge to main. No shared source files are modified and no new
dependencies or model downloads are needed.

## Four theories and stopping rules

1. **Generative correction from one hypothesis.** Replace candidate-only choice
   with full-transcript generation. Use frozen context and the raw Whisper text,
   without scoring labels or source speaker identity. GPT-6 Luna full DEV and a
   fixed, evenly spaced 12-clip Haiku 5.5 / GPT-6.1 Sol model comparison select a
   checkpoint before TEST. A theory survives only if it improves the DEV
   hit-minus-twice-FA objective over candidate-only correction.
2. **Generative correction from independent hypotheses.** Add Parakeet's output
   and genuine five-best CTranslate2 Whisper beams to the identical prompt. This
   tests whether missing acoustic alternatives, rather than only the output
   restriction, are the bottleneck. Kill if it does not beat single-hypothesis
   correction sufficiently to justify the extra acoustic pass.
3. **Disagreement routes cloud.** Symmetric normalized word edit distance between
   Whisper and Parakeet, calibrated on DEV only. Select from fixed thresholds
   .05/.10/.15/.20/.25/.30/.40/.50, require no more than 60% of DEV clips to use
   cloud, maximize hits minus twice FA, then minimize word errors and cloud calls.
   Replay cached Gemini/local outputs to measure quality; never claim fresh
   hybrid latency from this replay.
4. **Local context voting.** Replace a small aligned Whisper disagreement block
   only when Parakeet independently contains a supplied context term absent from
   that block. Preserve all other Whisper characters. At most six tokens per
   block and a two-token length difference; no insertions or broad rewrites.
   Kill if it cannot beat the DEV local baseline on the same objective.

The generative hypothesis follows [HyPoradise](https://arxiv.org/abs/2309.15701),
which uses n-best hypotheses to predict a corrected transcript rather than just
rerank one existing candidate. This is zero-shot inference, not the paper's
trained method or a replication of its reported gains.

## Measurement contract

- Balanced technical dataset v1; 55 DEV hard clips/66 targets and 55 TEST hard
  clips/58 targets, plus ten negative controls per split. Source reassignment
  makes this a seen-source stress replay, not a new independent holdout.
- Frozen pre-clip context only: weighted top64 terms, up to 1,500 summary
  characters and the last 4,500 characters of prior context snippets. No context
  expansion, injected target terms, current/future captions, references, miss
  labels, or source speaker names enter model requests.
- Use the complete per-clip fixed FA inventory and repository `score_text`:
  literal case-sensitive bounded target presence, distinct false inventory terms
  per utterance, and micro WER. Report hard clips separately from controls.
- Keep every attempted row and preserve raw text on LLM failure. Store prompts
  and responses on D:, tagged `s2-x-wildcard` with a cumulative $2 guard through
  `contextvoice.llm.chat`.
- Two bounded GPU-lock attempts timed out. CPU collection uses existing local
  models, two host threads, int8 Whisper and unquantized ONNX Parakeet. Beam
  alternatives come from real `generate(num_hypotheses=5)`, not prompt variants.
  Measured CPU timing must not be described as RTX 3060 performance.
- Freeze settings/source before TEST, retain outputs, and do not retune on TEST.

## Initial DEV evidence

Candidate-only Luna: 6/66, FA6, WER176/987 (17.83%). Raw: 0/66, FA6,
WER182/987 (18.44%). Full-transcript Luna: **21/66**, FA9,
WER176/987 (17.83%), client mean2.060 s/p50 1.549 s/p95 4.650 s.
Controls: 10/10 targets, FA0, one word error/213 reference words; local baseline
has zero word errors. These are DEV observations, not the final TEST result.

The fixed 12-clip pilot gives Luna and Haiku 4/14 targets and FA2 each;
Haiku has 33 versus Luna 34 word errors over 196 reference words. No meaningful
gain justifies promoting Haiku.

## Run and validation

```powershell
Set-Location C:/Users/senni/contextvoice-wt/s2-x-wildcard
$env:PYTHONPATH = "$PWD/src"
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/wildcard_s2.py collect --split dev --device cpu
& $python scripts/wildcard_s2.py generate --split dev --theory single --run v1
& $python scripts/wildcard_s2.py generate --split dev --theory multi --run v1
& $python scripts/wildcard_s2.py vote --split dev
# After deciding survivors, freeze once, then collect/evaluate TEST once.
& $python -m pytest tests/wildcard --basetemp D:/contextvoice-data/tmp/s2-x-wildcard-check -q
```

Six offline tests pass, checking request label isolation, independent-hypothesis
metadata isolation, normalization, bounded replacements, literal term boundaries,
and preservation of unrelated text. Scoped Ruff passes. Final integration advice
and evidence hashes will be added after TEST.
