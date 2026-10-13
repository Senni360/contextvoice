# Context audio/phone union: operational round 2

Worker `w/s2-x-context-theory`. Main and `w/s2-x-acoustic-verify` were merged into
this worktree before round 2. No shared pipeline or CLI edits were made.

**Result:** the frozen reference-free union scores **29/58, FA1** on balanced
TEST55, versus the matched acoustic augmentation baseline **28/58, FA1**. On
fresh219 it scores **147/237, FA15** in raw-only rescue, versus **139/237, FA14**.
With saved local choices preserved, it scores **149/237, FA14**, versus the
matched augmentation baseline **141/237, FA13**. Audio adds no operational
recovery over the phone-window-only arm on either TEST cohort.

**Recommendation:** merge the opt-in experiment and the cheaper phone-window
adapter for further evaluation. Keep audio retrieval diagnostic and product
defaults unchanged. The extra fresh false alarm and existing negative-control
false alarm do not support automatic promotion.

## From oracle retrieval to an executable selector

Round 1's audio diagnostic used reference-assisted locations. This round uses
only the saved raw Whisper transcript, its word probabilities/timestamps, audio,
and frozen pre-clip context. No reference, target label, or future context enters
span finding, retrieval, or acoustic verification.

`uncertain_spans` maps raw words to exact character offsets and slides one- and
two-content-token windows. Probabilities below .8 rank first; confident content
words also slide because errors can be confidently decoded. Function words,
negation, existing exact identifiers and path fragments remain protected.
Unaligned/bad timestamps fail closed to the original acoustic proposal set.
Word timestamp crops have 120 ms padding; windows shorter than 20 ms are excluded.
There were 632 DEV windows, 795 TEST windows and 3,620 fresh windows.

Phone retrieval ranks up to 128 supplied terms by minimum G2P distance over the
original verifier's three spelling/spoken forms. Audio retrieval uses the same
term inventory with EmbeddingGemma-2 document-prefix text vectors and audio-only
query vectors. Written terms remain exact supplied context entities. Neither
retriever selects a replacement or uses an LLM.

The union retains the original default/broad acoustic proposals and adds up to
three candidates from each retriever. Embedding cosine only gates audio proposals;
it is never a correctness confidence or an acoustic score. New candidates use
the spelling/phone similarity heuristic `.85*(1-distance)+.15*character_ratio`.
They enter the existing frozen broad-eligible lane with a separately recorded
`phone-window` or `audio-window` origin. Baseline proposal feature values survive
deduplication unchanged.

The selector is the acoustic branch's **unchanged s2-acoustic-v1 policy**:

```text
score = rewritten-minus-heard changed-window mean logprob
      + 4*(candidate_similarity-.68) - 4*phone_distance
accept if score >= -2 and phone_distance <= .42
```

Use written candidates, real audio, no silence subtraction. Original saved local
choices take priority over overlapping additions in augmentation mode. Rescue
starts from exact heard text. Teacher forcing still contains Whisper's language
prior and is not an independent calibrated acoustic probability.

## DEV selection and freeze

DEV: 55 lexical clips, 66 raw-missed targets, ten successful-raw controls. The
first development run added one uppercase/lowercase JPEG false term. A fixed
grid of proposal gates was evaluated on DEV only: 12/24 windows, word-probability
caps .35/.5/.7/.8/1, audio cosine 0/.65/.75, and fixed top-3 retrieval. The
acoustic thresholds/weights were never calibrated again.

Select minimum new FA relative to raw, maximum lexical hits, minimum word errors,
then minimum proposal exposure. The final DEV-selected gate is:

```json
{"sources":["phone","audio"],"max_spans":12,"top_k":3,
 "max_probability":0.7,"min_audio_cosine":0.75}
```

Spans are bounded/ranked before these filters; the measured collection computed
the full 24-window pool, then selected the frozen subset. All source/input hashes
and explicit settings froze before TEST55, at approximately 19:45 CEST. The
balanced TEST and fresh follow-up each have their own exclusive start marker;
neither was rerun or used for subsequent tuning. [Committed settings](context-union-freeze.json)
retain the full config, selector identity and four declared source ablations.

| DEV, saved-local augmentation | TermAcc | FA | Candidate coverage, top-3/source |
| --- | ---: | ---: | ---: |
| Original acoustic proposals | 12/66 | 6 | 18/66 |
| Added phone windows | 13/66 | 6 | 29/66 |
| Added audio windows | 13/66 | 6 | 25/66 |
| Added union | 13/66 | 6 | 31/66 |

All ten DEV controls stay unchanged, FA0. Raw DEV had FA6. Candidate coverage is
term presence anywhere in offered alternatives, not verified span localization.
For the union, top-3 means **each retriever's** top three plus baseline offers;
it is not a globally ranked three-element list or an accuracy upper bound.

## Frozen balanced TEST55

| Saved-local augmentation | TermAcc | FA | WER | Candidate coverage |
| --- | ---: | ---: | ---: | ---: |
| Acoustic baseline | 28/58 | 1 | 158/1121 = 14.09% | 34/58 |
| Added phone windows | 29/58 | 1 | 156/1121 = 13.92% | 42/58 |
| Added audio windows | 29/58 | 1 | 156/1121 = 13.92% | 39/58 |
| Added union | 29/58 | 1 | 156/1121 = 13.92% | 44/58 |

The new recovery is `teletext` from a two-word heard form. Both retrievers offer
it and the frozen selector accepts it. There is one matched target win, zero
losses; the union is character-for-character identical to the phone-only output
on all 65 clips. All ten TEST controls retain exact heard text, FA0.

This remains source-disjoint **seen-source replay**, ASR-error conditioned, with
four overlapping speakers and publisher references that lack independent listening.
TermAcc counts target presence per clip, not every repeated occurrence.

## Untuned fresh219 follow-up

Same freeze and public raw/context inputs, four new lectures/three lecturers.
The 20 successful-raw controls and their 24 correct labels are separate from the
219 lexical clips and 237 missing-target headline. No cloud outputs were read.
Two failed saved Luna rows fall back to raw; no paid calls were retried.

| Fresh219 | Raw-only rescue TermAcc / FA | Saved-local augmentation TermAcc / FA |
| --- | ---: | ---: |
| Acoustic baseline | 139/237 / 14 | 141/237 / 13 |
| Added phone windows | 147/237 / 15 | 149/237 / 14 |
| Added audio windows | 143/237 / 15 | 145/237 / 14 |
| Added union | 147/237 / 15 | 149/237 / 14 |

Rescue WER improves 385/4904 (7.85%) to 372/4904 (7.59%); augmentation improves
382/4904 (7.79%) to 369/4904 (7.52%). The union adds eight matched target wins,
zero target losses, and one lexical false term. It is again identical to phones
on every clip. Candidate coverage increases 137/237 to 173/237, versus 170/237
for phones alone.

All arms retain the 24 control labels but have **one control FA and two word
errors already present in the acoustic baseline**. No new control FA appears.
Thus total fresh FA including controls is 16 for union rescue and 15 for union
augmentation, compared with baseline totals 15 and 14 respectively. Do not hide
the control false alarm by reporting only lexical FA.

## Why the oracle union did not become an audio-specific gain

The additional audio-only proposals after frozen retrieval gates numbered **44
on DEV, 48 on TEST55, and 90 on fresh239**, beyond phones plus baseline. **None
passed the verifier's .42 phone-distance gate.** The audio candidates admitted
by that gate were already offered by phones or the original generator.

Audio is capable of complementary retrieval, but this selector explicitly
requires phone-compatible proposals, so the operational selector discards its
distinct candidates before teacher forcing. Raising recall does not demonstrate
additional recovery. A future DEV-only study would need an independent or
audio-aware selector; no threshold was loosened after seeing these TEST outcomes.

## 3060 latency and model size

Load the existing `google/embeddinggemma-2` checkpoint with `vision_config=None`.
The text+audio model has **576,613,664 parameters** (the approximately 570M
variant), bf16, and produces normalized 768-dimensional vectors. It suffices;
the vision tower/full 740M variant is unnecessary. No new model was downloaded.
Peak PyTorch allocation was **1,226,014,208 bytes, about 1.14 GiB**; this is not
total driver or CTranslate2 VRAM.

| Embedding stage | p50 | p95 | Mean |
| --- | ---: | ---: | ---: |
| Single span, 16 non-oracle DEV timing samples | 171.6 ms | 208.9 ms | 176.7 ms |
| Batch four, amortized per span on 632 DEV windows | 46.0 ms | 65.3 ms | 56.2 ms |
| Batch four, amortized per span on 795 TEST windows | 45.6 ms | 60.1 ms | 57.6 ms |

Timing includes feature extraction, tokenization, GPU forward, pooling and the
normalized vector's CPU transfer, with CUDA synchronization. It excludes model
loading, GPU-lock wait and CPU-to-GPU residency transfers. First audio batches
include kernel warm-up, which inflates the batched mean. Batch-four throughput is
not single-span response latency. Crops ranged from short words to a 4.64-second
window; the 16 single-span samples are a small timing sample, not a population.

The measured collection encoded every candidate window, including those later
discarded by the gate. Typical added embedding work is therefore substantial:
about 12.2 windows per TEST utterance. Short GPU leases were checked between
batches/utterances; the maximum measured fresh embedding lease was 45.73 seconds.
Models return to CPU/release residency before locks are released. All GPU work
completed and released; there are no pending jobs.

Full-union teacher-forcing stage p50/p95 was 279/349 ms on TEST65, with mean
237 ms including no-proposal clips and cold-kernel cases. CPU proposal preparation
p50/p95 was 75/304 ms and includes audio loading/hash checks. These are research
stage timings, not a complete push-to-talk latency benchmark. The phone-only
adapter avoids embedding allocation/inference entirely and keeps the useful
recoveries measured here.

## Mergeable APIs and reproduction

- `context/audio_candidates.py`: reference-free span finder, phone proposals,
  bounded GPU audio retriever, exact-term union and frozen proposal gate.
- `context/audio_verify_adapter.py`: `AudioUnionVerifier(gate=..., config=...)`.
  Its `verify_local(audio, raw, ctx, local_engine, local_text=...)` proposes,
  releases embedding residency, scores inside a Whisper session, releases it,
  and returns the existing `VerificationResult`. Failures retain prior local text.
  Use the committed `phone_plus_acoustic` gate to avoid loading EmbeddingGemma.
  Full union uses the committed `union_plus_acoustic` gate.
- `scripts/context_union_s2.py`: DEV collection/calibration, freeze, one balanced
  TEST. `scripts/context_union_fresh_s2.py`: one untuned fresh follow-up.
- New offline tests cover exact offsets, timestamp failures, negation/identifier
  protection, candidate grounding, baseline priority, gate behavior, model/session
  release and public fallback metadata. Shared contracts/CLI remain untouched.

The app owner should wire the callback only behind an explicit opt-in and call it
before network escalation. It owns short sessions; arrange the retained ASR/
verification sequence in the app owner's area rather than editing the shared
pipeline from this branch. It is not evidence that keep-heard rejections are
resolved speech or permission to suppress cloud for unsupported spans.

Use the shared Python, `PYTHONPATH=<worktree>/src`, and D: output directories:

```powershell
python scripts/context_union_s2.py dev --output D:/contextvoice-data/runs/s2-x-context/round2/NEW_DEV
python scripts/context_union_s2.py freeze --output D:/contextvoice-data/runs/s2-x-context/round2/NEW_DEV --freeze D:/contextvoice-data/runs/s2-x-context/round2/NEW_FREEZE.json
# Existing frozen TEST/fresh markers are consumed; do not rerun them.
python scripts/context_union_s2.py test --output D:/contextvoice-data/runs/s2-x-context/round2/NEW_TEST --freeze D:/contextvoice-data/runs/s2-x-context/round2/NEW_FREEZE.json
python scripts/context_union_fresh_s2.py --output D:/contextvoice-data/runs/s2-x-context/round2/NEW_FRESH --freeze D:/contextvoice-data/runs/s2-x-context/round2/NEW_FREEZE.json
```

Artifacts: `D:/contextvoice-data/runs/s2-x-context/round2/{dev-v2,test-v1,fresh-v1}`
contain protocols, raw proposal/score evidence, outputs, summaries and latency;
`frozen.json`, start markers and `selector-bottleneck.json` retain provenance.
References/transcripts/audio paths stay on D:, not in committed artifacts.

Validation: full relevant suite **289 passed, one skipped** before the final
CPU-only adapter option; the final adapter/proposer subset passes **14 tests**,
including the newly added no-audio-model contract. Ruff passes. **Round-2 cloud
spend $0; new dependencies none.** Round 1's cumulative worker spend remains
approximately $0.04763, below the unchanged $1.50 cap.
