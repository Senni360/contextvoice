# ContextVoice — final sprint report

**Build closed 2026-10-12 at 21:20 CEST on `96352cb`.** All implementation and
research changes are merged; subsequent changes are reporting only. Final
current-environment verification passed **2,022 tests, three Windows privilege
skips and 54 subtests**, with no remaining xfails. All 85 delegated tasks are
terminal and no queued child runs remain. The [evidence inventory](results/REPORT_EVIDENCE.md)
records frozen measurement provenance; the final release checks below separately
identify the current package and runtime. This is a Windows alpha with explicitly
unmeasured hardware and product-acceptance gates.

Full-tree Ruff retains 13 documented findings ([lint record](LINT.md)); scoped
checks pass. Source was not edited after the build cutoff to remove them.

## Decision

Keep the local dictation alpha and conservative, heard-first annotations. Exact
identifier **format restoration is useful** on synthetic coding speech. Independent
recognized phones add zero changes in deterministic fusion. The matched LLM phone
route reduces total FA versus the no-phone LLM but loses recall and worsens WER.
Context hints and unrestricted aliases can improve target spelling while
introducing wrong project terms into ordinary dictation. Neither the small-model
LLM experiments nor available speed diagnostics establish a production-quality
human dictation system.

The completed, frozen **Whisper 171-row synthetic repo holdout with standin context** gives
22/234 targets for raw ASR versus **129/234** for conservative aliases and recognized
phones alike. WER improves 815/1603→636/1603, but remains 39.68%; FA rises 8→18,
including 10 new false terms. **All 107 net target gains are formatting, with zero
phone-dependent changes.** This is useful identifier recovery with a remaining
accuracy/insertion tradeoff, not evidence of equivalent gains on human coding speech.
With **production** context on the same 171 clips, aliases and phones recover
**52/234** versus ASR 22/234, improve WER 815/1603→765/1603, and add 4 false terms
to 81 inherited ones. Production covers only 140/234 targets. The larger standin
gain must remain labeled as target-selected context evidence.

On that same Whisper standin holdout, matched no-phone LLM selection reaches
140/234 with FA32 and WER602/1603; recognized-phone LLM reaches 136/234 with FA20
and WER620/1603. Versus aliases, the phone LLM gains seven targets and adds two
false terms. Versus matched no-phone LLM, it reduces total FA by 12 (**13 removed,
one new**), loses four targets and worsens WER. This is a research selection tradeoff, not an overall
matched accuracy win or a change to the production default.

The separate **Parakeet** paired holdout yields 14/234→136/234 with standin context
(WER 839/1603→625/1603, FA 3→16), but 14/234→48/234 with production context
(WER 839/1603→778/1603, FA 92→99). Phones change zero outputs in either view.
Different backend results remain separate; these scores do not select a production winner.

The next product gate is a fresh, measured warm-model HTTP path plus manual microphone,
focus/paste and unseen human speech validation. The previous per-clip model lifetime
misses the latency target; a separately retained-session diagnostic meets p95 below
1.5 seconds only with context prepared outside the request. That is a useful engineering
lead, with a narrower scope than the proposed product.

## What exists

The integrated code provides Whisper large-v3-turbo and Parakeet TDT 0.6B v3 adapters;
repo/markdown/chat context collection; spoken forms and eSpeak G2P; independently
recognized wav2vec2 phones; conservative fusion with alternatives; experimental
n-best, constrained-span and Whisper trie decoding; candidate-only BYOK resolution;
manifest-based scoring with cache/timing provenance; a file CLI, FastAPI service and
Windows hold-to-talk delivery client. The runtime doctor inventories dependencies and
assets without asserting inference readiness. Default app policy disables ASR hints,
phones, decoder and resolver, retaining conservative fusion when available.
See [architecture](ARCHITECTURE.md), [app](APP.md), [rich format](RICH_FORMAT.md),
[runtime](RUNTIME.md), [quick start](QUICKSTART.md) and [evaluation](EVALUATION.md).

Independent fixes add conservative semantic alias handling, timestamp/coverage and
malformed-input guards, exact text preservation, failure denominators, contextual
cache identity, and Windows delivery safeguards. Offline regression tests and the
original authored quality fixtures establish contracts and wiring. Their perfect
or improved fixture scores are **not acoustic measurements**. New `--warm-model`,
HTTP lifetime and web-console integration are pending complete product validation;
do not transfer the retained-session diagnostic's scores to those interfaces.
The final suite has **2,022 passing offline tests, three Windows privilege skips
and 54 subtests**; these test contracts, not acoustic accuracy.

## Data and independence

| Dataset | Actual source and available scope | Scoring/split limits |
|---|---|---|
| Full coding | 600 Kokoro TTS clips, 985 target occurrences; ten pinned OSS repos, 48.95 min | Requests selected from a 100-term/repo **standin** collector. 420 DEV/180 TEST by repo. Eligible holdout **171 clips/234 targets** is complete, excluding nine pilot request overlaps; nine overlapping test requests are not promoted as holdout. |
| Paired production context | Same 600 WAVs and references, independently recollected 500-term/repo production context | Coverage **558/985**; 427 missing target occurrences across 285 rows remain scoring diagnostics. Missing targets must remain in denominators, never be injected into context. |
| Pilot coding | 30 TTS clips, 49 targets; 21 DEV/9 TEST | **All 30 are EXPOSED development/smoke evidence.** The nine-row test label does not make these blind holdout results. |
| Coding controls | 125 unique TTS requests, clean/noisy pairs = 250 WAVs; four contexts = 1,000 manifest rows | Twenty template families split before voice/noise/context expansion: 112 DEV/138 TEST clips. Clean DEV56 = 46 negatives +10 positives; clean TEST69 = 54 negatives +15 positives. Some earlier reviews exposed TEST examples; report frozen diagnostics honestly. |
| LibriSpeech | Actual human audiobook speech; all 240 selected clips/40 speakers measured by Parakeet | Empty context/targets; WER sanity evidence, TermAcc N/A. Not the full official test-clean corpus. |
| AMI technical | Actual human meeting speech; all 160 selected recordings, seven sessions/eight speakers measured | Fixed derived vocabulary; overlapping labels and uppercase references. Strict spelling and case-insensitive lexical accuracy differ. Not the full AMI corpus. |
| ContextASR English | Publisher TTS, all 120 BANK-family clips from one shard measured by Parakeet | Oracle entity lists; neither human dictation nor domain-balanced/production context. |
| HearInContext | Publisher CosyVoice2 TTS; **320 annotation rows, 40 WAVs, 20 parents** | Contradictory interpretations share audio. Four contexts have 80 rows each; only C3 has generic targets. Cluster comparisons by parent. |

The 171 coding holdout excludes overlapping requests/audio and DEV rows, but
repository contexts were seen in the exposed pilot. It is not wholly blind context
or human-speech validation. No changes derived from TEST are evaluated as new holdout wins.

Full frozen **LibriSpeech240 + AMI160** headline evidence is the ready independent
`public-human/full-cache-audit-v3` audit: **400 clips/800 outcomes**, exact audio,
context, model/backend/dependency/source/config and cache payload verification,
and 400/400 equality to each producer variant. Execution is verified cache replay,
not new full inference. The earlier 12-row and stopped duplicate fresh measurements
remain separate. Source `READY_PUBLIC_HUMAN_FULL.json` is true; owner document
[full human audit](results/PUBLIC_HUMAN_FULL.md) is integrated on main.

The [unfrozen auditor repairs](PROVENANCE_PORTABILITY.md), `cdfd487`, separately
reproduce 400 human rows, 500 original model responses and 250 compatibility rows,
with 61 original artifacts unchanged and zero new calls/spend. That acceptance
predates portable-config wiring `1136d8f`; the preserved human source manifest includes
`config.py`. The final source and repaired environment differ from that historical
plan: exact current-release reproduction of the full human run is unmeasured.
Use the pinned historical producer checkout/environment for exact reproduction;
the strict verifier correctly rejects changed recorded source or dependencies.
Historical completed scores remain valid; frozen producer identities are not regenerated.

Primary sources and licenses: [OpenSLR LibriSpeech](https://www.openslr.org/12/),
[AMI](https://groups.inf.ed.ac.uk/ami/corpus/),
[ContextASR-Bench](https://huggingface.co/datasets/MrSupW/ContextASR-Bench),
[HearInContext](https://huggingface.co/datasets/OPPOer/HearInContext),
[Kokoro](https://huggingface.co/hexgrad/Kokoro-82M).
Pinned revisions, selection policies and source attribution are in
[DATASETS.md](DATASETS.md), [SYNTHETIC.md](SYNTHETIC.md), [CONTROLS.md](CONTROLS.md)
and [PRODUCTION_CONTEXT.md](PRODUCTION_CONTEXT.md).

The final native hint-transport audit supersedes the earlier character-only
“untruncated” interpretation: requested top64 coverage production 184/985 becomes
**109/985 actually transported**, and standin 757/985 becomes **522/985**. Top16
transports all 160 selected terms across ten repos in each view, covering production
46/985 versus standin 213/985 targets. Selection membership and emitted token payload
are different measurements. Source: `D:/contextvoice-data/runs/context-transport/transport-audit-final.json`;
fingerprints are in the [inventory](results/REPORT_EVIDENCE.md). These are coverage
audits, not accuracy measurements or a license to tune ranking on holdout targets.

## Measured quality and timing

TermAcc is exact, case-sensitive, bounded written-term matching. **TermFA is total
distinct false inventory terms per utterance, including inherited ASR errors**;
it does not by itself identify new insertions. Control comparisons use the same
16-term project+garden inventory; empty active context would otherwise force FA
to zero by definition. WER below is micro edit errors/reference words, never an
average of per-clip WER. F = fresh pipeline wall; R = current cache/postprocess
replay; H = recorded original stage; C = fresh original resolver client call,
excluding saved ASR. Times are milliseconds; p50/p95 and measured n are separate.
“Unmeasured” means no fresh E2E result. Every available baseline variant, including
failures and partial runs, appears in the [complete evidence table](results/REPORT_EVIDENCE.md).

| Cohort / pipeline | N | TermAcc hits/count | FA total / per utt | Micro WER | Latency scope, p50/p95 ms; n |
|---|---:|---:|---:|---:|---|
| Full standin DEV, turbo plain | 420 | 122/741 | 25 / .0595 | 1616/4023 | F 389.71/765.78; 420 |
| Same DEV, turbo hints16 | 420 | 216/741 | 23 / .0548 | 1389/4023 | F 396.77/666.77; 420 |
| Same standin DEV, conservative aliases | 420 | 439/741 | 37 / .0881 | 1140/4023 | R 85.58/235.71; 420; fresh E2E unmeasured |
| Production-context DEV, same plain ASR hypotheses | 420 | 122/741 | 217 / .5167 | 1616/4023 | R 40.35/188.66; 420; fresh E2E unmeasured |
| Same production DEV, conservative aliases | 420 | 174/741 | 240 / .5714 | 1520/4023 | R 32.29/55.74; 420; fresh E2E unmeasured |
| Production DEV, hints16; verified 128+292 completion | 420 | 169/741 | 188 / .4476 | 1417/4023 | F 393.22/495.88; 420, pooled individual measured requests |
| Standin holdout171, turbo ASR | 171 | 22/234 | 8 / .0468 | 815/1603 | F ASR+phone producer 1204.14/3633.00; 171; standalone-ASR E2E unmeasured |
| Same frozen standin holdout, aliases / recognized phones | 171 | 129/234 | 18 / .1053 | 636/1603 | R aliases 6.68/11.68, fusion 7.93/12.93; 171 each; fresh fused E2E unmeasured |
| Same standin holdout, common shortlist + no-phone LLM | 171 | 140/234 | 32 / .1871 | 602/1603 | Recorded postprocess 8.82/7946.74; 171. H client 3509.19/14648.85; 73. App R 8.20/60.50; 171; no fresh E2E |
| Same common shortlist + recognized phones + LLM | 171 | 136/234 | 20 / .1170 | 620/1603 | Recorded postprocess 8.67/968.70; 171. H client 1790.76/4520.73; 9. App R 8.61/47.89; 171; no fresh E2E |
| Same standin holdout, hints16 | 171 | 32/234 | 1 / .0058 | 680/1603 | F 371.58/456.09; 171 |
| Same standin holdout, hints16 + aliases / phones | 171 | 121/234 | 11 / .0643 | 528/1603 | R aliases 14.79/20.99, fusion 9.82/16.79; 171 each; fresh cumulative E2E unmeasured |
| Production holdout, same plain ASR | 171 | 22/234 | 81 / .4737 | 815/1603 | R 7.27/12.08; 171; no new ASR |
| Same production holdout, aliases / phones | 171 | 52/234 | 85 / .4971 | 765/1603 | R aliases 26.90/41.65, fusion 30.35/47.74; 171 each; fresh E2E unmeasured |
| Same production holdout, hints16 | 171 | 25/234 | 101 / .5906 | 729/1603 | F 386.50/463.87; 171 |
| Same production holdout, hints16 + aliases / phones | 171 | 48/234 | 104 / .6082 | 694/1603 | R aliases 45.93/68.02, fusion 42.80/60.51; 171 each; fresh cumulative E2E unmeasured |
| Parakeet standin DEV, plain | 420 | 125/741 | 15 / .0357 | 1795/4023 | R 10.71/17.15; 420; separate producer fresh subset described below |
| Same Parakeet DEV, aliases / phones | 420 | 489/741 | 32 / .0762 | 1222/4023 | R aliases 7.89/13.10, fusion 8.96/15.19; 420 each; fresh fused E2E unmeasured |
| Parakeet production DEV, same plain hypotheses | 420 | 125/741 | 234 / .5571 | 1795/4023 | R 9.07/13.52; 420 |
| Same Parakeet production DEV, aliases / phones | 420 | 181/741 | 262 / .6238 | 1679/4023 | R aliases 37.68/70.40, fusion 34.89/55.23; 420 each |
| Parakeet standin holdout171, plain | 171 | 14/234 | 3 / .0175 | 839/1603 | R 9.43/12.59; 171; fresh full pipeline unmeasured |
| Same Parakeet standin holdout, aliases / phones | 171 | 136/234 | 16 / .0936 | 625/1603 | R aliases 7.28/11.87, fusion 6.90/10.54; 171 each |
| Parakeet production holdout, same plain hypotheses | 171 | 14/234 | 92 / .5380 | 839/1603 | R 8.13/14.55; 171 |
| Same Parakeet production holdout, aliases / phones | 171 | 48/234 | 99 / .5789 | 778/1603 | R aliases 32.52/54.41, fusion 33.17/47.33; 171 each |
| Structural coding DEV64, turbo plain | 64 | 23/115 | 5 / .0781 | 250/599 | ASR/phones recorded; fresh full comparison unmeasured |
| Same DEV64, constrained aliases / recognized phones | 64 | 74/115 | 7 / .1094 | 178/599 | Cache-only postprocess; per-row timing absent, fresh E2E unmeasured |
| Matched DEV110 (coding64 + negative46), no-phone LLM | 110 | 76/115 | 7 / .0636 | 180/921 | Recorded postprocess 1.91/9.29; 110. H client 17142.60/125575.87; 7; fresh E2E unmeasured |
| Same DEV110, recognized-phone LLM | 110 | 75/115 | 7 / .0636 | 183/921 | Recorded postprocess 1.92/9.36; 110. H client 15515.56/15515.56; 1; fresh E2E unmeasured |
| Controls DEV56, turbo plain | 56 | 3/10 | 0 / .0000 | 11/387 | F 347.90/1130.24; 56 |
| Same DEV, old unconditional aliases / fusion | 56 | 10/10 | 46 / .8214 | 40/387 | R aliases 26.49/35.36; fusion 650.88/2827.91; 56 each |
| Same DEV, frozen conservative acoustic policy | 56 | 3/10 | 0 / .0000 | 11/387 | Cache-only; fresh E2E unmeasured |
| Controls clean TEST69, turbo plain / deterministic lexical / phones / app replay | 69 | 9/15 | 0 / .0000 | 14/468 | Producer ASR+phones F 1076.14/3397.36; 69; decoder/app are cache-only |
| Same control TEST69, matched no-phone / phone LLM | 69 | 9/15 both | 0 / .0000 | 14/468 both | App R .89/1.71, .92/1.71; 69 each. H no-phone client 22456.18/22456.18; 1; phone calls 0; no fresh E2E |
| Controls clean TEST69, tiny.en unhinted | 69 | 0/15 | 0 / .0000 | 32/468 | Saved ASR; fresh E2E unmeasured |
| Same tiny.en TEST, project-hinted | 69 | 15/15 | 17 / .2464 | 36/468 | Saved ASR; fresh E2E unmeasured |
| Same tiny.en TEST, context-only candidate resolver | 69 | 12/15 | 6 / .0870 | 22/468 | C 983.83/1391.46; 69 |
| Same tiny.en TEST, bias-supported candidate resolver | 69 | 12/15 | 10 / .1449 | 30/468 | C 970.11/1364.97; 69 |
| Exposed tiny.en TEST, Sonnet 4.5 context-only / biased | 69 | 0/15 both | 0 / .0000 | 32/468 both | C 7162.12/8788.17 → 7075.14/7821.01; 69 each; all replies fail schema to base |
| Same exposed TEST, DeepSeek v3.2 context-only | 69 | 4/15 | 0 / .0000 | 32/468 | C 1421.97/3363.23; 69; saved ASR |
| Same exposed TEST, DeepSeek v3.2 bias-supported | 69 | 6/15 | 0 / .0000 | 28/468 | C 1437.57/3942.29; 69; saved ASR |
| Exposed TEST, Sonnet framing-repair replay, context-only | 69 | 6/15 | 2 / .0290 | 25/468 | Cache-only; current replay timing unmeasured; zero new calls/spend |
| Same framing replay, bias-supported | 69 | 4/15 | 1 / .0145 | 26/468 | Cache-only; current replay timing unmeasured; zero new calls/spend |
| Exposed pilot ALL, tiny.en ASR | 30 | 12/49 | 1 / .0333 | 106/344 | H ASR; fresh E2E unmeasured |
| Same pilot, frozen lexical / recognized-phone fusion | 30 | 31/49 | 3 / .1000 | 73/344 | Cache-only; **0/30 phone-dependent changes** |
| Exposed pilot TEST9, tiny.en base / n-best LLM | 9 | 0/10 | 1 / .1111 | 38/96 | H ASR p50 1467.9; n=9. LLM R p50 .5, H call p50 1438; fresh E2E unmeasured |
| Same pilot TEST, lexical candidates + LLM | 9 | 4/10 | 4 / .4444 | 30/96 | R .54/.75; n=9. H call 1133.10/1397.02; n=6; fresh E2E unmeasured |
| Same pilot TEST, recognized phones + context + LLM | 9 | 3/10 | 3 / .3333 | 35/96 | R 75.17/152.20; n=9. H call 1361.58/6689.10; n=5; fresh E2E unmeasured |
| Same pilot TEST, PyTorch trie zero / frozen strength2 | 9 | 0/10 both | 1/.1111 → 2/.2222 | 41/96 → 40/96 | F 968.00/2791.36 → 1236.80/1707.40; 9 each |
| Human LibriSpeech240, audited Parakeet plain / conservative aliases | 240 | N/A, 0 targets | 0 / .0000 | 167/5560 both | H ASR 919.32/2567.75; R shared paired audit 4.22/8.28; n=240 per scope; no fresh full-run measurement |
| Human AMI160, audited Parakeet plain / conservative aliases | 160 | 0/201 strict both; lexical 198/201 both | strict 0; lexical 1/.00625 both | 276/3400 both | H ASR 704.24/1643.86; R shared paired audit 5.89/11.00; n=160 per scope; no fresh full-run measurement |
| Oracle-TTS ContextASR120, Parakeet plain / conservative aliases | 120 | 336/888 both | 0 / .0000 | 2006/12839 both | Plain F 5140.76/6718.57; aliases R 411.23/775.90; 120 each |
| Hear320 TTS annotations, Parakeet plain / conservative aliases | 320 | 32/66 both | 0 / .0000 | 180/2128 both | Plain F 506.74/857.39; **40**; aliases R 22.18/28.51; 320 |

Legacy 12-row and earlier Hear logs lack full context snapshots; their FA
completeness is unverified. New full-public rows retain complete context inventories.
Hear's zero generic FA is not homophone safety: branch recall and competing-branch
error are each **37/80 (46.25%) in every condition**, with zero conditioned gain.
All 20 parents are complete; the earlier companion's parent-bootstrap recall CI is
[40%, 50%]. The old unconditional AMI12 aliases changed strict 0/15 to 15/15 while
lexical accuracy stayed 15/15. The new conservative AMI160 run keeps strict 0/201
and lexical 198/201 unchanged: uppercase source labels do not measure lexical
recognition failure. The full-public conservative hypotheses match plain in all
four datasets. ContextASR counts are per-row target labels, including labels
that recur across utterances. [Earlier paired public evidence](results/PAIRED_ROUND2_PARAKEET_CPU.md);
full-public arithmetic is in the [inventory](results/REPORT_EVIDENCE.md).
The human audit preserves 441.957 seconds of recorded producer ASR (stage RTF
0.1367) separately from 18.684 seconds of current replay/audit (RTF 0.00578).
Producer cold/warm startup is unknown. A stopped duplicate fresh run retained
209 matching predictions: model load 24.419 s (n=1), first ASR 11.986 s (n=1),
warm 208 ASR RTF 0.1277 under shared CPU load. It is not full 400 latency evidence.
AMI's one lexical false term is `DESIGN` against `DESIGNS`, already in plain;
there are zero alias text/casefold changes or new lexical false insertions.

## What worked, what failed

The complete standin DEV hints comparison recovers 94 additional target occurrences
and reduces WER by 227/4023 words. Its 23 false terms comprise **10 new and 13
pre-existing** errors; a lower total FA does not imply insertion-free hinting.
This is a DEV, target-selected synthetic result. Production plain outputs reuse the
same hypotheses but count 217 false terms against a larger inventory: cross-inventory
FA rates are not a treatment comparison. Guarded aliases recover a net 317 more
standin targets, adding 12 new false terms and retaining 25 inherited ones. The
production view recovers 52 more targets, adding 23 new false terms and retaining 217
inherited ones. Its lower recovery and larger raw FA reflect both collector coverage
and vocabulary-size differences (500 versus 100 terms/repo); do not attribute the
raw FA difference solely to more insertions. Within each view, matched plain/alias
comparisons remain valid. Production hinted DEV is complete across disjoint 128
and 292 batches: all 420 IDs/context hashes match plain, with identical ASR config,
source and dependency versions. It has 169/741 hits, 188 false terms and 1417/4023
WER; its FA comprises 53 new and 135 inherited terms, with 82 prior errors removed.
Percentiles above use the 420 actual individual timing samples, not summed medians.
The 171-row
standin comparison is complete; its earlier 119-row progress was never adopted
as the headline. Numeric policy froze at 19:02:56 CEST and the full independent
context catalog release froze at 19:11:39 CEST, before held-out inference. Click,
pytest and rich repositories are absent from the DEV64 calibration. TEST includes
no negatives, so its negative insertion rate is unmeasured; total FA includes
10 new and 8 inherited terms. The separate exposed control diagnostic remains
9/15 targets, zero FA and 14/468 WER with phones/no-phones identical.
All paired production holdout variants succeed 171/171 and retain **234 headline
targets**, including 94 absent from production context. Available-target coverage
is 140/234; conditional alias recovery 45/140 is a separate diagnostic, never
substituted for 52/234 overall. Seven ASR-recovered targets are outside production
context, so context coverage is not a hard ceiling on generic ASR recall.
Production hints introduce 38 new false terms and retain 63, removing 18 old ones;
standin hints introduce 0 and retain 1, removing 7. Cumulative hint+alias results
trade lower WER for different target recovery/false alarms; no TEST configuration
or threshold was selected from these outcomes. Source arithmetic and hashes:
`report-draft/paired-audit-1951.json` in the [inventory](results/REPORT_EVIDENCE.md).

The new constrained DEV64 cohort recovers 51 additional targets, all through format
restoration, with **zero acoustic accepted spans or phone-dependent changes**.
Its 46 negative constraint clips retain zero FA and 6/322 WER. The independent
pilot and completed 171-row deterministic holdout fusion also have zero phone increment. Sparse CTC
spike coverage causes conservative
gates to abstain; lowering a gate is a research setting, not evidence of robustness.
See [fusion calibration](results/FUSION_CALIBRATION.md) and the raw
`fusion-acoustic/coding-dev64-constrained-v1.json` and `frozen-coding-dev-v1.json`
fingerprints in the [inventory](results/REPORT_EVIDENCE.md).
The holdout source is `fusion-acoustic/coding-heldout171-frozen-v2.json`, numeric
freeze `e8edf8d1f9d1c3f4fecc8d3fcb6f0856e3b8085b5e83da4b0b4a82e91a7732e8`,
released catalog freeze `fdcf60a50e04f3977301afb49d6cda24bea75f2f7c945da996400378a2ef2cc8`.
Independent report-side scoring reproduced every 171 final row, 129/234 hits,
18 false terms and 636/1603 WER, with zero row mismatches or phone/no-phone text
differences; its fingerprinted audit is also in the inventory. Earlier baseline
arithmetic reconciled 5,227 successful rows with zero metric/summary mismatches.

Report-side scoring independently reconciled all 12 Parakeet DEV420/holdout171
quality variants with zero row mismatches. Within standin DEV, aliases add 17 new
false terms to 15 inherited; production DEV adds 28 to 234. Standin holdout adds
13 to 3; production holdout adds 7 to 92. All paired phone outputs equal lexical
aliases. The separate DEV acoustic producer has only **356 fresh full-pipeline
samples of 420**, p50/p95 838.37/2871.87 ms, excluding session startup/cleanup;
64 rows reuse part of the pipeline. Its pooled 420 wall timings mix executions.
The holdout producer has zero fully fresh pipeline samples, so cached phone-stage
reuse cannot establish fresh fused latency. Source: `parakeet-audit-2022.json`
in the [inventory](results/REPORT_EVIDENCE.md). Full holdout eligibility also checks
against every DEV420 request/audio; no additional overlap excludes the retained 171.

The early interrupted CPU hints log retains one success and five errors: 2/2 hits
on its successful clip, but only 2/10 attempted targets recovered; 15 of 21 requested
DEV clips were unattempted. Five errors are position-limit failures. Its one fresh
sample is 28,407 ms; neither 100% successful-row recall nor this partial run is a
full-cohort measurement. The appendix keeps flushed rows absent from checkpoint reports.

Unrestricted aliases turn ordinary “use state”, “rich” and “click house” into code
terms. The conservative policy removes that demonstrated harm at the cost of
abstaining on ambiguous positives. Old tiny.en lexical/phone LLM results describe
their recorded fusion revision; they are not validation of the newer conservative
default. On the exposed pilot, phone LLM 3/10 trails lexical LLM 4/10. Trie test
recovers no targets and doubles false terms despite a one-word WER improvement.
[Decoder evidence](results/DECODER_REAL_ROUND2.md).

The new [matched decoder comparison](results/DECODER_CONTROLS.md) freezes policy
on DEV64 plus 46 independent control negatives before the 171-row TEST predictions
are accessed (freeze 19:32:58 CEST; first prediction access 19:34). Both GPT-4.1-mini
arms start from the same label-independent ASR/context shortlist, but routing is
different: the phone arm filters eligibility and supplies recognized phones, making
only **nine recorded client calls versus 73** without phones. Prompts also differ.
The FA tradeoff therefore **cannot isolate LLM phoneme understanding from stricter
acoustic eligibility, abstention and fewer queries**. Shared pre-filter inventory does
not mean matched admissible choices or call counts.
The DEV-selected **5% phone coverage** gate is a weak research setting; the production
50% default is unchanged. On TEST, 16/171 outputs differ between LLM arms, with zero
unique extra target recoveries from phones and four from no-phone. FA is 24 new +
8 inherited for no-phone, versus 12 new +8 inherited for phone. Relative to no-phone,
phone reduces total FA by 12 through **13 removals and one new false term**.
Both app routes match
all direct outputs. All 69 controls remain 9/15, zero FA and 0/54 negative insertion
clips, but **both arms make zero requests on all 54 negatives**. Phone LLM abstains
on every control; the one no-phone request is positive. Thus
this does not validate selection safety when alternatives are admissible. No noisy
control companions or human audio were evaluated. No TEST-dependent tuning occurred.

Original 73/9 coding client calls have recorded p50/p95 3509.19/14648.85 and
1790.76/4520.73 ms; direct-stage medians are dominated by abstentions. Client scope
includes network and shared-ledger waiting, so it is not pure model speed. App timings
reuse exact cached replies and saved acoustics. Final-source replay reproduces every
route on all 240 held-out clips without new calls, and 329 offline tests include all 43 independent
cases with expected-failure suppression removed. Tag spend $0.0240312 already belongs
to the authoritative global ledger; it is not added again. Report-side scoring independently
reconciles all 18 DEV110/171/control69 method totals, including new/inherited FA;
`matched-decoder-audit-2026.json` is fingerprinted in the inventory.
The [independent matched review](REVIEW_MATCHED_DECODER.md), commit `7e8bdbd`,
finds no new blocking defect and reproduces all 350 direct/app pairs per arm using
91 exact selected request hashes, without fresh calls. It checks recorded provenance,
not an independent recognizer rerun. Report-side paired audit independently confirms
16 differing rows, zero/four unique recoveries and 13 removed/one new false term.

Candidate-only resolution improves the frozen tiny.en TEST-family clean-control tradeoff,
but still inserts `Clause`/`Rich` into ordinary text and misses three `AuthProvider`
targets after choosing `Provider` on a shorter `provider` span. **AuthProvider was
offered at index 2** in the actual frozen prompt; these are choice/span-alignment
failures, not absent-candidate evidence. Context-only
has 3/54 negative insertion clips; bias-supported has 7/54, versus hinted ASR 17/54.
FA totals additionally include three wrong `Provider` terms on positive clips.
Zero out-of-choice terms does not establish correct choices. DEV-derived vetoes
did not fire on TEST. The newer turbo controls have no decoder/LLM changes or calls;
an LLM-named pipeline that abstains on every row is not a measured model benefit.
[Resolver evidence](results/RESOLVER_CONTROLS.md).
The additional fixed-prompt model comparison is complete on previously exposed
TEST examples. Sonnet 4.5 falls back on all 138 TEST responses for schema failures;
its zero insertions reflect base preservation, not validated semantic selection.
DeepSeek's context-only/bias-supported variants recover 4/15 and 6/15 with zero FA
on 54 negatives, but miss most positives. All 15 TEST targets are offered in each
inventory; correct availability does not establish correct selection. The worker's
offline audit reconciles 500 scored rows / 488 settled calls, $1.84768057944 on its
tag, with zero unresolved tag reservations and no TEST retuning. These are lexical
posthoc TTS diagnostics, not audio-phone evidence or new blind-model benchmarks.
The separate [framing compatibility diagnostic](results/RESOLVER_COMPAT.md)
uses a DEV-derived terminal-JSON adapter with the frozen choice validator/vetoes.
On exposed TEST it accepts 74/138 previously rejected Sonnet frames; context-only
recovers 6/15 with FA2 and WER25/468, biased 4/15 with FA1 and WER26/468.
Both retain zero negative insertion clips, yet wrong `Provider` on positive clips
still contributes FA. Original strict results remain unchanged. This is cached
response reconstruction with **zero new spend/calls**, not a new blind model run.
The missing provider envelope/finish reason prevents proving truncation from an
output-cap observation. Remaining failures do not establish semantic inability.

The final bounded turbo trie attempt exits natively with
`0xc0000005` before model load; a later isolated torch/CUDA tiny tensor check passes,
and loader preflight raises MemoryError with 5,008,592,896 bytes free commit. No full DEV,
winner, TEST or TermAcc measurement exists, and the crash cause is unproven.
The [completed turbo report](results/TRIE_TURBO.md) points to verified artifacts
`D:/contextvoice-data/runs/trie-turbo/completion.json`
and `probe-slot.log`: both children exited, GPU lock was verified free, no further
retries under the 480-second grant. No loaded-model batch artifact proves unloading.

The public Whisper GPU run is **interrupted**, with 32 retained LibriSpeech rows
and zero finalized dataset groups. It stopped at a normal session boundary under
RAM pressure; both processes exited. These partial rows are diagnostic, never a
full human comparison or an active run. The full human headline stays Parakeet400.

## Latency and runtime decision

The retained-session diagnostic uses 12 synthetic DEV clips/8 voices, hints and
fusion off, RTX 3060 CUDA, with fresh ASR on every request. “Cached” here means
**cached repository context, not cached ASR hypotheses**. Both model sessions were
loaded before these request timings; startup/initialization remains separate.

| Actual GPU path / context | Samples | Request p50/p95 ms | Under1500 | Quality over same 12 clips |
|---|---:|---:|---:|---|
| Per-clip Whisper lifetime, subsequent/fresh context | 11 | 3813.89/5529.70 | 0/11 | Full12: 2/18 terms, FA 9/12, WER 47/131 |
| Per-clip Whisper, cached context | 12 | 2471.33/4465.89 | 0/12 | Same quality |
| Per-clip Parakeet, subsequent/fresh context | 11 | 9203.56/10147.76 | 0/11 | Full12: 3/18 terms, FA 8/12, WER 46/131 |
| Per-clip Parakeet, cached context | 12 | 7182.83/8529.43 | 0/12 | Same quality |
| Retained Whisper, subsequent/fresh context | 11 | 1115.41/3166.48 | 6/11 | Full12: 2/18, FA 9/12, WER 47/131 |
| Retained Whisper, cached context | 12 | 377.39/1035.48 | 11/12 | Same quality |
| Retained Parakeet, subsequent/fresh context | 11 | 783.89/2755.56 | 7/11 | Full12: 3/18, FA 8/12, WER 46/131 |
| Retained Parakeet, cached context | 12 | 190.46/897.54 | 11/12 | Same quality |

Including each cached-context request's measured external preparation gives p95
2859.41 ms Whisper / 2728.82 ms Parakeet. Thus p95 below 1.5 seconds is confined to the already
loaded, already context-prepared request diagnostic; 11/12 requests, not all, meet
the threshold. No stage medians are summed. The actual Whisper HTTP attempt failed
before any requests; Parakeet HTTP was skipped under the prior lane decision.
`performance-gpu/summary.json` explicitly has `status=partial` and
`release_established=false`; inference children exited and native release was
verified, but device-wide/coordination release is a different claim.

The **new actual warm HTTP** Whisper attempt has a retained partial artifact at
`warm-http/whisper-warm.json`: `status=failed`, `failure_type=ReadError`, eight
successful cached-context requests of twelve expected and zero fresh-context
requests. Partial quality is 3/12 targets, FA 7/8=.8750, WER 30/84. All-request HTTP
p50/p95 is 417.64/14932.37 ms (n=8), including first model use 22088.16 ms; after
that first request, steady 409.44/1285.26 ms (n=7), with 6/7 under 1500. Including
actual precollection gives p95 22331.56 ms. Health reported residency despite
incomplete request delivery; shutdown cleared the model and closed the worker.
Steady **including precollection** is 2610.71/12907.15 ms (n=7), so the complete
request work misses the target. Conservative fusion changes **2/8 outputs**, both
format restorations; its 7 false terms are already present in the base ASR.
The corrected immutable logging supersedes any earlier 6/8-change statement.

Parakeet's first HTTP request times out after a 35-second client bound, with
**zero retained successful rows**; no quality or latency percentile is measured.
Both children exited gracefully and the shared GPU lock was acquirable afterward.
Whisper's direct native state was unloaded; Parakeet's native snapshot is null,
while its adapter was cleared and process exited. Do not turn that null into a
direct unloading observation. The final episode remains **partial**. These are
retained failure diagnostics, not complete HTTP acceptance or a paired cold/warm
comparison. [Performance evidence](results/PERFORMANCE_RELEASE.md); new warm
HTTP owner documentation is integrated on main; acceptance remains partial.

Separate cache-off GPU measurements on three fixed nonpilot DEV clips include
context preparation, native model load/release and processing, excluding CLI startup
and scoring. Whisper plain/hints/aliases/fusion fresh p50/p95 is respectively
2892.42/2927.41, 2458.45/2477.98, 2482.68/3982.36 and 5308.88/9989.38 ms
(n=3 each). This small cohort includes first phone-model load and shared-machine
contention; it neither establishes population latency nor meets the target.
Source `coding-dev3-whisper-gpu-uncached/report.json` is in the inventory.

Runtime-install independently tested both CPU/GPU ORT installation orders in a
disposable D: environment. GPU-last matches GPU wheel files and advertises CUDA;
CPU-last overwrites shared native files despite GPU metadata remaining present.
That isolated audit's GPU session readiness was **not tested**. Root subsequently
stopped all target jobs, verified quiescence and repaired the shared environment
offline, CPU first and GPU last. Both distributions/import now match **1.24.4**;
all **325 GPU RECORD hashes** match and fresh CPU Identity passes. A separate
profiled CUDA Identity kernel passes with CPU fallback disabled, and Torch
**2.11.0+cu128** reports CUDA available. These are native readiness checks, not
new ASR or latency benchmarks. Evidence is under
`D:/contextvoice-data/runs/final-runtime/` (`repair.log`, `cuda-health.json`,
`final-pytest.log`, `privacy-final.json`).

The [packaged console audit](RELEASE_AUDIT.md), evidence commit `9e23629`, verifies
the 202,489-byte wheel (SHA256 `50b813d63cc155af4fbbf5cc395556b91cca7a9c44a336da294a248351a6af8d`),
all seven UI assets/78 hashed RECORD entries, and isolated wheel/editable CLI,
metadata-only doctor and fake-ASR HTTP checks. Dependencies were borrowed from the
shared environment; this does not establish clean dependency resolution, GPU readiness
or inference quality. The audit predates subsequent console hardening.
The audited wheel's default personal repository path required an explicit environment
override: this is a **historical wheel limitation**. Current source `1136d8f` uses
the [portable path helper](CONFIG_PORTABILITY.md) for checkout, common Git main root
and installed-wheel cwd defaults; explicit environment and D: storage choices remain.
The lead reports 101 scoped checks and Ruff passing. The final integrated-wheel
audit at `96352cb` passes: **210,656 bytes, 82 members, 81 hashed RECORD entries**,
all seven current web assets byte-identical and eight local references valid.
Both installed-wheel and editable probes establish 19 package module paths,
CLI/doctor, fake-ASR HTTP, token/origin/CSP parity, disabled interactive docs and
working OpenAPI. Dependencies are borrowed from the repaired shared environment;
this is not a fresh full dependency resolution. Evidence:
`D:/contextvoice-data/runs/release-audit/final-root/report.json`; wheel SHA256
`4f25cdb29399c5229c8e104f8d5f0a96a28a4a4c8a018e91ad1f403dc71132fb`.
Independent browser review identified startup-track, placeholder contrast and stale
clipboard-notice issues. Owner commit `36a868b` fixes all three: 35 Node assertions,
83 synthetic browser checks, 13/13 independent streams and contexts closed, placeholder
contrast 5.804:1. Root adoption is integrated on main via `4fe1b68`. The
[closure review](REVIEW_WEB_CONSOLE.md) closes all three reproductions: unchanged
startup assertions pass before TODO removal; 35 Node assertions and 114 independent
pytest cases pass, with two Windows symlink skips. Placeholder/stale-copy closure
adopts the owner's 83 browser checks against identical source; this is **not a new
browser or rebuilt-wheel run**. Actual microphone hardware and clipboard/paste remain
unmeasured. The historical UI score is not reassessed.

The final application owner commit `9507e53` separately fixes cleanup after engine
close failures, nonfinite duration/config limits and malformed bearer headers.
Its seven independent reproductions pass, with 403 distinct offline cases across
prior acceptance, final review and new tests. Root `8bb9e0e` integrates the fixes;
the [second independent review](REVIEW_FINAL_APP_R2.md) closes all three original
findings, with all 51 original assertions passing before marker removal. Offline
closure does not prove real native resource recovery.
A later P3 review identifies reporting of native `BaseException` cancellation, with
no observed leak or admission bypass. Owner `ded240a` preserves the original pending
request cancellation after cleanup; the unchanged independent assertion and normal
uncancelled exception test pass. Root integrates the follow-up and removes its
marker after the unchanged assertion passes. The final extension privacy fix also
prevents signature defaults and wrapper exception text entering public errors;
its independent HTTP regression passes. No actual credential was loaded or exposed
by the synthetic reproduction. Final HEAD/index scan covers **432 files**, with
zero unexpected findings; final wheel scan verifies all seven current asset bytes.

## Runnable Windows commands

Run from the final integrated main checkout. These examples use existing local
assets and D: outputs. They are reproduction instructions, **not experiments run
by this report worker**. Doctor/evidence are read-only; transcribe/server/desktop
perform the selected inference only when deliberately invoked.

```powershell
Set-Location C:\Users\senni\contextvoice
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& $python -m contextvoice.cli doctor --json --metadata-only
$audio = 'D:\contextvoice-data\datasets\synth-coding-pilot\audio\synth-click-0000.wav'
$repo = 'D:\contextvoice-data\repos\click'
& $python -m contextvoice.cli transcribe $audio --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --output annotated
& $python -m contextvoice.cli serve --host 127.0.0.1 --port 8765 `
  --device cpu --no-asr-hints --fusion-mode conservative
# Optional resident model path, supported by merged CLI help:
# Replace the serve command above; this is NOT a validated latency configuration.
& $python -m contextvoice.cli serve --host 127.0.0.1 --port 8765 `
  --device cpu --warm-model --no-asr-hints --fusion-mode conservative
# In a second PowerShell, after the server is listening:
curl.exe http://127.0.0.1:8765/health
# Open the local console manually: http://127.0.0.1:8765/console/
curl.exe -H 'Content-Type: audio/wav' --data-binary '@D:\contextvoice-data\datasets\synth-coding-pilot\audio\synth-click-0000.wav' `
  'http://127.0.0.1:8765/transcribe?output=annotated'
# Deliberate manual microphone check; terminal delivery first:
& $python -m contextvoice.cli desktop --server-url http://127.0.0.1:8765 `
  --output annotated --include-system-note
```

Hold Ctrl+Alt+Space, speak, release; `--paste` is a separate opt-in after verifying
focus retention. Microphone capture, real target-app paste, cancellation/focus changes
and unseen human dictation have no manual acceptance record in this sprint. A UI,
healthy server or successful synthetic WAV does not establish those behaviors.
`--warm-model` keeps ASR loaded after first use until exit; CUDA residency holds the
shared GPU lock exclusively. HTTP validation is partial and web-console manual
validation is pending. The [release checklist](RELEASE_CHECKLIST.md) owns the product gate.

Offline report refresh from the report worktree:

```powershell
Set-Location C:\Users\senni\contextvoice-wt\report-draft
$env:PYTHONPATH = "$PWD\src"
& D:\contextvoice-data\venv\Scripts\python.exe scripts/report_evidence.py `
  --output D:\contextvoice-data\runs\report-draft\inventory-refresh.json `
  --markdown docs/results/REPORT_EVIDENCE.md
```

## Spend, remaining gates and next steps

At **21:24 CEST**, authoritative shared `contextvoice.llm.spent_usd()` returned
**$2.2564974144400014**, including any unresolved reservations. This is a moving, global ledger
snapshot, not the sum of workers' individually quoted subtotals. The report worker
spent **$0**, made no model/network/install calls and added no dependencies.
All **85 tasks across 79 worker threads** are terminal: 84 completed, one initial
ASR attempt failed and was recovered by its completed retry. No pending later
runs remain. All branch heads are ancestors of main; audited superseded history
was closed with an ancestry-only merge preserving the exact tree. See
[worker closure](WORKER_CLOSURE.md) and [branch recovery](BRANCH_CLOSURE.md).
The last independent ledger audit found zero unresolved reservations. No paid
calls occurred afterward. Preserve failed/unbilled and cached-call distinctions;
the ledger was not reset.

1. Preserve the completed paired DEV/171-row holdout freezes and reconcile final
   source/hash/latency reviews. Keep production coverage and full scoring denominators
   separate; use a new independent corpus for improvements derived from these TEST results.
2. Validate the merged warm-model HTTP product with request, startup, context preparation,
   lock/lifetime and cache scopes separated. Keep quality and latency on the same rows.
3. Record manual microphone/annotated delivery/paste behavior; then collect unseen human
   coding and ordinary dictation with independently collected realistic context.
4. Keep conservative aliases and optional annotations. Improve span alignment/choices on DEV;
   require a new independent holdout for any phone/LLM claim or semantic guard tuning.
5. Prioritize relevant context and caching before larger decoder experiments. Preserve
   negative controls, literal spelling, WER and false-insertion tradeoffs together.

Remaining acceptance work: complete fresh warm HTTP measurements; manual
microphone/paste and unseen human coding speech; and a newly pinned full benchmark
of the final source/environment. Existing partial/failure artifacts remain
explicitly provisional. An absent measurement is not a zero. Current source,
package, runtime, privacy, spend and worker closure are verified as stated above.
