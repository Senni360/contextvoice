# Local acoustic verification: frozen balanced technical replay

Research worker: `w/s2-x-acoustic-verify`. Completed 2026-10-13, before 21:15 CEST.
**Adopt the scorer and benchmark as an opt-in experiment.** The primary frozen
local-plus-acoustic policy recovers **28/58 targets, FA1, WER14.09%**, versus the
saved code-suggestions + Luna baseline **19/58, FA1, WER14.90%**. It adds nine
target recoveries without adding a false alarm to that baseline. A fresh-source
evaluation is required before making this a product default.

The hoped-for reliable acoustic veto was a negative result: it loses two correct
local recoveries and still accepts the baseline's false alarm. No FA0 claim.

## Protocol and provenance

- Read TEAM, STATUS, HARD_HUMAN, CODE_REPAIR2, and ARCHITECTURE; edits and commits
  are confined to the assigned worktree. No shared contract or product file changed.
- Dataset: `D:/contextvoice-data/datasets/s2-hard-human-balanced-technical-v1` via
  `runs/s2-hard-human/READY_BALANCED_TECHNICAL.json`. DEV has 55 lexical clips / 66
  missed terms plus 10 controls; TEST has 55 lexical clips / 58 missed terms plus
  10 controls. Controls are reported separately, never included in headline TermAcc.
- Reuse the exact raw Whisper transcripts, audio hashes, frozen per-clip contexts,
  full fixed FA inventories, and saved `balanced-tech-{dev,test}-code-v3-luna-v1`
  local resolver outputs. No cloud outputs are read and no LLM requests are made.
- All parameter exploration used DEV. Freeze: **17:03:40.981800 UTC / 19:03:40 CEST**.
  TEST was collected once, into `runs/s2-x-acoustic/test-v1`; its exclusive
  `frozen-v1.test-started.json` marker prevents another test with that freeze.
  Three policies were specified before TEST; augmentation was the primary policy.
  No source/settings tuning followed TEST.
- Each GPU allocation/inference holds `WhisperEngine.session()` / `gpu_lock`.
  Sessions limit active inference to 60 seconds, checked between clips, and release
  residency on exit. Final DEV took 31.8 seconds including admission/model load;
  TEST took 19.4 seconds. The pilot's admission/load wait took about 148 seconds;
  its active scoring was under a second per clip. Lock wait is not inference latency.
- Shared Python `D:/contextvoice-data/venv/Scripts/python.exe`, worktree `src` on
  `PYTHONPATH`; weights/artifacts on D:. Spend **$0**, new dependencies **none**.
  Existing large-v3-turbo CT2 weights, CUDA float16; CTranslate2 4.8.2,
  faster-whisper 1.2.1, Torch 2.11.0+cu128, NumPy 2.2.6.

This is an ASR-error-conditioned, source-disjoint **replay**, not population
accuracy or blind generalization. Most audio was previously evaluated by the
team, sources were already seen, and four speakers overlap across splits.
Publisher references lack independent listening. TermAcc counts literal term
presence, not every occurrence: a repeated `night` can be corrected once and
score a target hit while another occurrence remains wrong.

## Theories tested

### 1. Strict teacher-forced rewrite likelihood

`CTranslate2.Whisper.align()` forces each candidate transcript and returns token
probabilities. Importantly, this is **P(text | audio, preceding text)**, not
P(audio | text). It contains Whisper's language/spelling prior. CT2 normalizes
these probabilities over the text vocabulary and does not return an EOT score.
See the [official API](https://opennmt.net/CTranslate2/python/ctranslate2.models.Whisper.html)
and [implementation](https://github.com/OpenNMT/CTranslate2/blob/master/src/models/whisper.cc).
The API inserts `notimestamps` itself; the supplied prefix is only `sot_sequence`.

For each proposed replacement, score the heard transcript and rewritten transcript
against the same audio. Compare full sequence log probability, or a local window
after the common token prefix through the changed tokens plus three common suffix
tokens. Also compare mean log probability over that window. The latter is a
tokenization-sensitive compatibility heuristic, not a sequence likelihood ratio.

Every reference-correct DEV proposal had a negative raw local sum margin. Requiring
a positive winner margin with broad proposals recovered **0/66**, FA6, WER18.44%.
The model prefers the text it already decoded. Reject this as a hard verification rule.

### 2. Cancel the decoder prior using silent audio

Force the same candidate texts against silence of identical duration and subtract
the candidate-minus-heard silence delta from the real-audio delta. This helped some
names but did not reliably handle homophones and abbreviations. Silence is an
out-of-distribution surrogate, not the true marginal text prior.

For a zero-margin broad local-sum rule using written candidate forms,
silence subtraction recovered **5/66**, FA7 (one new FA), WER17.93%. DEV's best
zero-new-FA tuned cancellation rule recovered **11/66**, FA6, WER17.33%; the chosen
uncancelled compatibility rule recovered 12. Silence subtraction was dropped before
TEST, eliminating a second encoder/decoder pass.

Some float16 probabilities underflow to zero. The scorer floors at `1e-30` before
logging; severe penalties are censored rather than reliable tail probabilities.
This is another reason not to interpret these numbers as calibrated confidence.

### 3. Candidate-only re-decoding around a timed span

Map proposed character spans to saved raw word timestamps, crop with 0.6 seconds
of padding on both sides, and re-decode with a prompt containing only the heard
span and its context candidates. Keep the original utterance except an original
proposal whose exact written candidate appears in the crop output (case-insensitive).
No reference text enters the model or acceptance operation.

Both standard and broader generators recovered **2/66**, FA6, WER18.24%. Short
windows and candidate prompts did not beat teacher-forced compatibility. This
DEV-only ablation is preserved in `scripts/acoustic_verify_decode.py`; it was not
run on TEST. Prefix-trie re-decoding was not tried.

### 4. Combine compatibility, phone distance, and context evidence

The standard code generator offers 13/66 DEV targets. Loosen only its lexical
similarity `.35 -> .25`, phone proxy distance `.24 -> .42`, and candidate score
`.68 -> .55`. Existing function-word, negation, inflection, identifier-fragment,
and known-correct-identifier protections remain. Broad DEV coverage is 18/66,
with 86 proposals in 37 clips; 67 proposals are reference-absent. Candidate forms
are written spelling, deterministic lowercase/split spelling, or explicit frozen
context spoken forms, bounded to three; there are no hand-authored term aliases.

Explore 4,320 DEV policies: three modes, two generators, six acoustic features,
written/all forms, three prior/phone combinations, and ten fixed thresholds.
Select by minimum **new** false terms relative to raw, maximum lexical hits,
minimum word errors, minimum total FA, then strongest threshold. Verification is
restricted to written forms so it shares the final efficient scoring pass.

The frozen score is:

```text
mean_logprob(rewritten changed window | audio)
  - mean_logprob(heard changed window | audio)
  + 4 * (candidate_similarity - 0.68)
  - 4 * phone_distance(heard, candidate)
accept if score >= -2 and phone_distance <= 0.42
```

Context enters through the candidates and their similarity; a separately tried
`log1p(term.weight)` prior was not selected. Score written forms only; no silence.
These numbers are heuristic scores, never probabilities. Highest score wins among
overlapping proposals, with deterministic offset/spelling tie-breaks. Apply edits
from the end of the original text to preserve character offsets.

As a diagnostic, applying the same frozen rule to silence alone on DEV recovers
14/66 but creates **13 new false terms** (FA19). Real audio's useful contribution
is rejection of implausible proposals; target recall alone does not prove acoustic
verification. Removing similarity/phone contributions from the selected real-audio
rule keeps 12 hits but creates one new false term (FA7).

The primary **augment** mode preserves every saved local resolver choice, gives
those choices priority on overlaps, and adds accepted acoustic proposals. **Rescue**
starts from heard without the resolver. **Verify** only accepts local-selected
proposals that pass the score; failures abstain to exact heard text.

## Frozen results

Headline metrics below cover the 55 lexical clips only. FA checks all fixed context
terms. WER is normalized micro word errors / reference words (DEV987, TEST1121).

| Frozen policy | DEV TermAcc | DEV FA | DEV WER | TEST TermAcc | TEST FA | TEST WER |
|---|---:|---:|---:|---:|---:|---:|
| Raw Whisper | 0/66 | 6 | 18.44% | 0/58 | 0 | 16.86% |
| Standard code + saved Luna | 6/66 | 6 | 17.83% | 19/58 (32.8%) | 1 | 14.90% |
| Acoustic rescue, broad | 12/66 | 6 | 17.22% | 26/58 (44.8%) | 1 | 14.27% |
| Local veto verifier, standard | 6/66 | 6 | 17.83% | 17/58 (29.3%) | 1 | 15.08% |
| **Local + acoustic augmentation, broad** | **12/66** | **6** | **17.22%** | **28/58 (48.3%)** | **1** | **14.09%** |

All ten controls in each split retain 10/10 terms, FA0 and WER0 under every frozen
policy. The nine extra TEST terms are HTTPS x2, Herbert x1, NITE x3, Pernilla x1,
remote control x1, and teletext x1, spread across six source lectures/meetings.
They add no Ur/Web gains; that previously seen lecture contributes much of the
baseline's existing recovery. The retained FA is HTTPS on the same clip as the
local baseline (`mit-security-l14-3304340`). The veto rule rejects two genuine
recoveries and fails to reject that false alarm.

### Added latency

TEST measures the efficient frozen pass (written candidates, real audio only).
It re-encodes the utterance, teacher-forces bounded batches of four rewrites, and
does not re-run ASR or LLM resolution. These are warm active stage times; GPU lock
wait/model load, saved ASR, and saved resolver latency are excluded.

| Added stage | Mean / all 65 utterances | p50 | p95 |
|---|---:|---:|---:|
| Teacher-forced scoring | 259.2 ms | 269.8 ms | 333.5 ms |
| Both proposal passes + G2P | 38.5 ms | 24.1 ms | 106.2 ms |
| Total experimental stages | **297.6 ms** | **291.9 ms** | **450.2 ms** |

For the 55 lexical clips, total mean is **350.6 ms**, p50 309.6, p95 455.5.
For 44 candidate-bearing TEST clips, scoring mean is 382.9 ms, p50 282.5,
p95 435.3. Twenty-one clips have no proposals and skip the model score. There
are 98 TEST proposals. Proposal timing includes both standard and broad passes,
so it conservatively includes work the baseline already performs.

DEV collected all acoustic ablations, including spoken forms and silence; its
mean scoring time was 448.5 ms over all clips. Do not use that
diagnostic cost as the final policy's deployed latency. Cold model admission
remains an integration cost if scoring is invoked outside a retained ASR session.

## Files, reproduction, and integration

- `src/contextvoice/acoustic_verify/scorer.py`: reusable, opt-in model-borrowing
  scorer and label-free paired evidence extraction; no product imports it.
- `scripts/acoustic_verify_s2.py`: deterministic candidates, saved-local edit
  reconstruction (including multiple edits), DEV calibration, freeze validation,
  exclusive TEST marker, full inventory scoring, and output/provenance artifacts.
- `scripts/acoustic_verify_decode.py`: localized DEV re-decoding ablation.
- `tests/acoustic_verify/`: offline contracts for indexing, sequence versus mean
  effects, identical spoken forms, invalid inputs, batching, overlap priorities,
  heard abstention, and preservation of multiple local choices.
- This report, committed freeze and results JSON files preserve the small evidence
  summary; large/raw artifacts remain under `D:/contextvoice-data/runs/s2-x-acoustic/`.
  `dev-final-v1/evidence.jsonl` and `calibration-grid.json`, `dev-crop-v1.json`,
  `frozen-v1.json`, `test-v1/{evidence,outputs}.jsonl`, and `summary.json` are the
  measured artifacts. Dataset/source hashes are frozen; `native-identity.json`
  also records installed versions and the existing model configuration hash.

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/s2-x-acoustic-verify/src'
$py = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $py scripts/acoustic_verify_s2.py dev --output D:/contextvoice-data/runs/s2-x-acoustic/NEW-DEV
& $py scripts/acoustic_verify_s2.py calibrate --output D:/contextvoice-data/runs/s2-x-acoustic/NEW-DEV --freeze D:/contextvoice-data/runs/s2-x-acoustic/NEW-FREEZE.json
# Use this only for a future independently authorized frozen evaluation;
# the existing frozen-v1 TEST is already consumed and must not be rerun.
& $py scripts/acoustic_verify_s2.py test --output D:/contextvoice-data/runs/s2-x-acoustic/NEW-TEST --freeze D:/contextvoice-data/runs/s2-x-acoustic/NEW-FREEZE.json
```

For product integration, the lead should add an explicit experimental setting in
the app owner's pipeline. Inside one short retained `WhisperEngine.session()`,
obtain raw ASR, build standard/broad heard-first proposals, and borrow the loaded
backend for `ForcedWhisperScorer(...).score(audio, rewrites, include_silence=False)`.
Compare each rewrite with the heard score using `pair_evidence`. Release the
scorer/session and GPU **before** calling the existing LLM resolver. Then preserve
resolver choices and add compatible nonoverlapping proposals using the frozen
augment policy. Failures should fall back to the existing local result. Keep
scores and transcript choice metadata for inspection.

The scorer currently re-encodes audio; sharing the first ASR encoder output could
reduce cost but was not measured. The runner's decision logic is research code in
the script; a product adapter needs to expose that policy within the app owner’s
area. No edits to `types.py`, `config.py`, `util.py`, `llm.py`, or `pyproject.toml`
are requested for merging this research branch.

Next: fresh-source acoustic negatives and minimal-pair controls, explicit repeated
occurrence scoring, and an independent phone/CTC model for discrimination that is
not circular with Whisper's own decoder. Preserve the frozen TEST results; do not
adjust thresholds on its HTTPS false alarm.

Validation: **259 passed** in `tests/acoustic_verify tests/fusion` with a unique D:
basetemp; Ruff passes for both experiment scripts, the new package, and its tests.
No network/GPU was required by those unit tests. Measured GPU inference itself
completed successfully on all 65 DEV and all 65 TEST clips.
