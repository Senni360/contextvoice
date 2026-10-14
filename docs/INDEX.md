# ContextVoice documentation index

Map of every `docs/**/*.md` file in the repo, on `main` and on `w/s3-*` worker
branches, grouped by topic. Generated from git refs (read-only); see
`docs/analytics/docsindex.md` for the method and the contradiction findings.

- **Coverage at this refresh:** 131 docs on `main`, 19 branch-only (6 `docs/analytics/`,
  12 `docs/ideas/`, 1 other) = 150 total. `docs/*.json` freeze/result sidecars are
  companions of the `docs/ideas/` docs and are not listed individually.
- **Refresh:** 2026-10-14 19:5x CEST. `main` = the live lead branch (`refs/heads/main`);
  `w/s3-*` = Claude co-lead workers.
- **Status vocabulary:** `main` = merged to main; `branch-only <branch>` = exists only
  on that branch; `superseded by X` = later doc replaces it; `stale` = numbers known
  out of date but not formally replaced.
- Sprint key: **S1** = 2026-10-12 alpha, **S2** = 2026-10-13, **S3** = 2026-10-14,
  **S4** = forward-looking research.

---

## Product usage (app, console, T3 mic)

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [QUICKSTART.md](QUICKSTART.md) | Windows quickstart: venv, commands, console, troubleshooting; the current user entry point. | S3 | main | Warm HTTP steady p50/p95 409/1285 ms (7 reqs); aliases 52/234 prod vs 129/234 standin |
| [APP.md](APP.md) | Application alpha: CLI + web console + assembled pipeline. | S1 | main, partly superseded by S2/S3 app docs | Project hotwords 21/25 positives but 38/100 negative insertions; no hints 3/25, 0/100 |
| [APP_T3.md](APP_T3.md) | T3 live context + global hotkey dictation (`--follow-t3`). | S2 | main | — |
| [PRODUCT3.md](PRODUCT3.md) | Sprint-3 product integration status; defaults (local Whisper, conservative fusion, no resolver/cloud). | S3 | main | — |
| [WEB_CONSOLE.md](WEB_CONSOLE.md) | Dependency-free browser console at `/console/`; capture + review UI. | S1 | main | 17/17 Node, 26/26 DOM @1280/390/320 px, 5/5 mic checks |
| [WEB_HARDENING.md](WEB_HARDENING.md) | Web console race/permission hardening. | S1 | main | 24/24 owner Node, 11/11 independent, 13/13 capture contexts closed |
| [WEB_BRIDGE.md](WEB_BRIDGE.md) | Local browser API bridge over `contextvoice serve`. | S1 | main | — |
| [CONSOLE2.md](CONSOLE2.md) | Sprint-2 console: uncertainty review, plain-copy draft. | S2 | main | — |
| [T3_MIC.md](T3_MIC.md) | Separate T3 Code composer mic fork (opt-in local web dev fork). | S2 | main | Best local preset 1/2 exact, native 2/2 identifier terms |
| [T3_MIC_STREAMING.md](T3_MIC_STREAMING.md) | T3 mic streaming contract: partial text while recording. | S3 | branch-only `w/s3-c-micux` | — |
| [CONTEXT_SESSION.md](CONTEXT_SESSION.md) | Composer-supplied context sessions from the T3 fork. | S2 | main | — |
| [AGENT_OUTPUT3.md](AGENT_OUTPUT3.md) | Sprint-3 agent-ambiguity output mode (W). | S3 | main | 84/84 agent calls succeed; 24/24 DEV calls; spend $0.27389 |

---

## Results reports (headline results)

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [REPORT.md](REPORT.md) | S1 final sprint report (build closed 96352cb). | S1 | main, superseded by REPORT2/REPORT3 | Raw ASR 22/234 vs aliases 129/234; WER 815/1603→636/1603 (39.68%); prod covers 140/234 |
| [REPORT2.md](REPORT2.md) | S2 final report, the reference baseline table for S3. | S2 | main | Private T3: Sol 55/85 + 12 wrong; balanced TEST55: Luna 19/58, acoustic 28/58; fresh219 141/237 |
| [REPORT3.md](REPORT3.md) | S3 progress draft (final by 23:20). | S3 | main, active | Gate 55→45/85; lexicon 117→152/237; local streaming p50/p95 0.643/1.132 s |
| [results/BASELINES_PAIRED_CODING.md](results/BASELINES_PAIRED_CODING.md) | Paired coding-heldout171, standin vs production context. | S1 | main | prod aliases 52/234 TermAcc (22.22%) vs standin 129/234 (55.13%) |
| [results/BASELINES_REAL.md](results/BASELINES_REAL.md) | Real baseline matrix (LibriSpeech/AMI/coding). | S1 | main; ledger is historical | coding heldout171: WER 50.84%, TermAcc 9.40%; 0 paid calls |
| [results/CONTEXT_ABLATION.md](results/CONTEXT_ABLATION.md) | Frozen 600-row production context coverage. | S1 | main | Prod covers 273/543 target strings, 315/600 rows; top16/64 covers 21/97 strings |
| [results/DECODER_CONTROLS.md](results/DECODER_CONTROLS.md) | Frozen matched-candidate decoder results. | S1 | main | ASR 22/234 FA8 WER 50.84%; aliases 129/234 FA18 WER 39.68%; no-phone LLM 140/234 FA32 WER 37.55% |
| [results/DECODER_REAL_ROUND2.md](results/DECODER_REAL_ROUND2.md) | Real-audio decoder round 2 (9 pilot utterances). | S1 | main | Phones 3/10 vs no-phone lexical LLM 4/10 vs baseline 0/10 |
| [results/ERROR_ANALYSIS.md](results/ERROR_ANALYSIS.md) | Offline error analysis of recorded outputs. | S1 | main | 420 clips: plain 122/741, hints 216/741; FA 25→23 |
| [results/FUSION_ACOUSTIC.md](results/FUSION_ACOUSTIC.md) | Acoustic-only DEV replay, 80 configs. | S1 | main | ASR = no-phone = phone fusion: 3/10 hits, 0 FA, 11/387 WER (2.84%) |
| [results/FUSION_CALIBRATION.md](results/FUSION_CALIBRATION.md) | Cached DEV calibration for conservative fusion. | S1 | main | Frozen policy 3/10, 0/46 insertions, 25/387 WER; identifier mode 10/10 but 36/46 insertions |
| [results/NOISE_ABLATION.md](results/NOISE_ABLATION.md) | Matched clean/noise ablation on cached hypotheses. | S1 | main; data pending | Parakeet plain 5.029% WER both clean and noise, 0/25 hits |
| [results/PAIRED_ROUND2_PARAKEET_CPU.md](results/PAIRED_ROUND2_PARAKEET_CPU.md) | Paired companion, existing Parakeet CPU outputs. | S1 | main | 320/320 rows; C3 strict 32/66, WER 45/532 |
| [results/PAIRED_STATUS.md](results/PAIRED_STATUS.md) | Paired benchmark scorer status. | S1 | main | Scripted output 320/320; C3 TermAcc 0.0 over 66 targets, lexical 1.0 |
| [results/PERFORMANCE_RELEASE.md](results/PERFORMANCE_RELEASE.md) | CPU harness + bounded CUDA DEV latency/quality. | S1 | main | Fresh 11 reqs p50/p95 2235/3051 ms, TermAcc 31.25%, WER 33.61%; cached p50 960 ms |
| [results/PUBLIC_HUMAN_FULL.md](results/PUBLIC_HUMAN_FULL.md) | Full frozen human-eval cache audit/replay. | S1 | main | LibriSpeech WER 3.004%; AMI strict TermAcc 0/201, lexical 98.51%, WER 8.118% |
| [results/REPORT_EVIDENCE.md](results/REPORT_EVIDENCE.md) | Evidence inventory (1449 L): every measured run/variant. | S1 | main | Authoritative spend snapshot $2.25649741 (20:48) |
| [results/RESOLVER_COMPAT.md](results/RESOLVER_COMPAT.md) | Cached resolver framing compatibility. | S1 | main | DEV context 8/10 hits WER 4.910%; TEST 6/15 WER 5.342% |
| [results/RESOLVER_CONTROLS.md](results/RESOLVER_CONTROLS.md) | Posthoc resolver controls on actual ASR. | S1 | main | v3: 0/46 insertions, 10/10 positive; DEV WER 5.168% |
| [results/RESOLVER_MODELS.md](results/RESOLVER_MODELS.md) | Resolver model comparison on frozen controls. | S1 | main | GPT-4.1-mini 10/10, 0/46 insertions, WER 5.168%, median 1163 ms |
| [results/TRIE_TURBO.md](results/TRIE_TURBO.md) | TorchWhisper Turbo prefix-trie logits experiment. | S1 | main; failed/parked | 0/64 coding DEV and 0/12 negative rows completed; no winner |
| [results/VISUALS.md](results/VISUALS.md) | Offline-extracted report visuals. | S1 | main | raw→aliases 22/234→129/234 (standin); 22/234→52/234 (prod) |
| [results/WARM_HTTP.md](results/WARM_HTTP.md) | Warm-model real HTTP validation. | S1 | main | Whisper 8/12 cached, 0/12 fresh; steady p50/p95 409/1285 ms; TermAcc 3/12 |

---

## Context and T3

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [CONTEXT.md](CONTEXT.md) | Offline repo/markdown/chat context collector + budgets. | S1 | main | Median 16522→10696 ms; 40-name probe 29/40→40/40 |
| [CONTEXT_RANKING.md](CONTEXT_RANKING.md) | Semantic candidate-pool ranking before selection. | S2 | main | EmbeddingGemma 130/130 balanced, 269/269 fresh; first-rank p50 16.2 ms |
| [T3_CONTEXT.md](T3_CONTEXT.md) | T3 conversation context collection + timestamp joins. | S2 | main | Unhinted raw Whisper TermAcc 6/11; old/new fusion identical 7/11, WER 8.52% |
| [T3_GENERATIVE2.md](T3_GENERATIVE2.md) | S2 T3 generative handoff (Sol/Flash on private messages). | S2 | main | HTTP p50/p95 Sol 4.654/9.542 s, Flash 1.893/8.878 s; public 225/237 separate |
| [PRODUCTION_CONTEXT.md](PRODUCTION_CONTEXT.md) | Production-context ablation on the 600-utterance corpus. | S1 | main | — |
| [PRONUNCIATIONS.md](PRONUNCIATIONS.md) | Optional coding-term pronunciation enrichment. | S1 | main | Pilot 53/926 terms +82 forms, 0/39 rank gains; prod 157/5000 +237 forms |
| [CONTEXT_SESSION.md](CONTEXT_SESSION.md) | (also listed under product usage) | S2 | main | — |

---

## ASR engines and transport

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [ASR_MEASUREMENTS.md](ASR_MEASUREMENTS.md) | S1 ASR context/hint measurements (GPU retry worker). | S1 | main | No context 1/5; hints 5/5 WER 0; 250/250 identical plain vs context |
| [CLOUD_ASR.md](CLOUD_ASR.md) | Optional cloud ASR (OpenAI transcribe, Gemini audio). | S2 | main, partly superseded by S3 OpenRouter transport | Balanced TEST55 Gemini 40/58 (68.97%), WER 15.52%; $2 tag cap |
| [FAST_AUDIO2.md](FAST_AUDIO2.md) | Fast audio tiers (Gemini Flash etc.). | S2 | main | TEST55 45/58 WER 13.56% client p50/p95 1.667/9.561 s; fresh219 156/237 WER 14.27% |
| [HYBRID2.md](HYBRID2.md) | Whisper+gated-cloud hybrid engine. | S2 | main | TEST55 24/58 FA1; fresh 15/66→... ; controls zero routed |
| [MODELS2.md](MODELS2.md) | S2 LLM request/model comparison + pricing. | S2 | main | Every fresh model 10/10 DEV targets; raw ASR 3/10 WER 6.46% |
| [MODEL_RESIDENCY.md](MODEL_RESIDENCY.md) | Keep-model-loaded residency tradeoffs. | S1 | main | Cached resident p50/p95 Whisper 377/1035 ms, Parakeet 190/898 ms |
| [AUDIO_CATALOG3.md](AUDIO_CATALOG3.md) | S3 OpenRouter audio-model discovery. | S3 | main | 25/25 dedicated STT + 13 Gemini chat canaries pass; settled cost $0.0175 |
| [OPENROUTER_ASR3.md](OPENROUTER_ASR3.md) | S3 OpenRouter batch ASR transport. | S3 | main | 5 paid requests ≈ $0.000893 |
| [CLOUD_CHUNKS3.md](CLOUD_CHUNKS3.md) | Experimental timestamped cloud chunk engine. | S3 | main | DEV6 p50/p95 1389.97/1906.94 ms; TEST6 1153.80/1366.11 ms |
| [BAKEOFF3.md](BAKEOFF3.md) | S3 private dictation bake-off (silver labels). | S3 | main | 60% of family votes within normalized word distance 0.12 |
| [STREAMING3.md](STREAMING3.md) | Incremental local transcription while recording. | S3 | main | Last chunk before Stop committed 65.7%; TermAcc/WER not measured |
| [PERFORMANCE.md](PERFORMANCE.md) | App performance release protocol (how to measure). | S1 | main | — |

---

## Correction, gate and decision

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [RICH_FORMAT.md](RICH_FORMAT.md) | RichTranscript spans + BYOK resolver. | S1 | main | GPT-4.1-mini 6/6 exact terms, 0 context FA; 42 calls $0.0184 |
| [DECISION.md](DECISION.md) | Per-span keep/ask/substitute decision interface. | S2 | main | Unhinted TermAcc 3/10 WER 6.46%; hinted 6/10 but 21/46 insertions |
| [FUSION.md](FUSION.md) | Conservative local context fusion (no LLM). | S1 | main | No-phone mapping 6/6 exact terms at 4/6 phone recall |
| [DECODER.md](DECODER.md) | Experimental decoder (n-best, constrained spans, trie). | S1 | main | Constrained spans 3/4, WER 0.0690; small fixtures |
| [PROPOSAL_GATE3.md](PROPOSAL_GATE3.md) | S3 proposal gate over generative edits. | S3 | main | Sol gated 45/85 (44 pre-fix), 2/12 events survive; gate CPU p50 0.244 ms |
| [ACOUSTIC_GATE3.md](ACOUSTIC_GATE3.md) | Exact proposal acoustic bridge (teacher-forced). | S3 | main | Acoustic component p50/p95 461/695 ms; 3/5 clips scoreable, 0/100 errors |
| [FAST_CORRECTION3.md](FAST_CORRECTION3.md) | Fast incremental text-only correction. | S3 | main | Groq GPT-OSS120B tail 0.587/0.854 s; Flash Lite tail 1.429/2.151 s |
| [REPAIR2.md](REPAIR2.md) | Heard-first speech repair suggestions. | S2 | main | DEV 19/19 lossless, 5/5 lexical misses offered; warm p50/p95 19.6/33.1 ms |
| [MISS_FIX2.md](MISS_FIX2.md) | Spoken-form miss fix adapter. | S2 | main | DEV55 offers 13/66→14/66; balanced replay 26/58 held |
| [CODE_REPAIR2.md](CODE_REPAIR2.md) | Code-identifier suggestion experiment. | S2 | main | TEST v2 14/58, v3 26/58 targets; warm p50 4.5–8.8 ms |
| [TYPESAFE3.md](TYPESAFE3.md) | TypeSafe/Jev decision backend experiment. | S3 | main; not promoted | 8/14 renderings; 0/6 positives recovered vs S gate 5/6 |
| [MEMORY3.md](MEMORY3.md) | Explicit-review correction memory. | S3 | main | Gold pending; $0 |
| [TRAINING2.md](TRAINING2.md) | S2 learned-decision training attempt. | S2 | main; no gain | Fresh219 0/237 hits, FA3, WER 11.28% (same as raw) |

---

## Lexicon and phonetics

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [LEXICON3.md](LEXICON3.md) | S3 project lexicon + spoken forms + phonetic index. | S3 | main | Target offerings 117/237→152/237; combined p50/p95 35.2/481.2 ms (n=632) |
| [PHONETICS.md](PHONETICS.md) | Phonetics/G2P search library. | S1 | main | 30/30 top-1 on voicing substitution, 34.48 ms median search |
| [PHONETICS_MEASUREMENTS.md](PHONETICS_MEASUREMENTS.md) | Windows phonetics build/search measurements. | S1 | main | 5000 terms: whole median/p95 97.26/215.20 ms; substring 0/20 top-1 |
| [PRONUNCIATIONS.md](PRONUNCIATIONS.md) | (also under context) | S1 | main | — |
| [ideas/c-spoken.md](ideas/c-spoken.md) | Spoken forms + sound-alike index (`contextvoice.lexicon`). | S3 | branch-only `w/s3-c-spoken` | 200 queries assert p95 < 5 ms CPU |
| [ideas/c-miner.md](ideas/c-miner.md) | Personal dictation lexicon miner. | S3 | branch-only `w/s3-c-miner` | Utterance length p50/p95 29/195 words; filler 2.8%; identifier-like 7.2% |
| [ideas/d-vocab.md](ideas/d-vocab.md) | Public developer vocabulary `dev_terms.jsonl`. | S3 | branch-only `w/s3-d-vocab` | Not audio-measured (candidate source only) |

---

## Data and evaluation corpora

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [EVALUATION.md](EVALUATION.md) | Evaluation API + metric definitions/discipline. | S1 | main | TermAcc exact case-sensitive; WER NFKC/lowercase/punct-strip |
| [DATASETS.md](DATASETS.md) | Public evaluation datasets (LibriSpeech, AMI, etc.). | S2 | main | s2-hard-synth 96 Kokoro; 58/60 rows have prior dialogue |
| [PAIRED_METRICS.md](PAIRED_METRICS.md) | Offline paired-benchmark companions. | S1 | main | Strict written TermAcc vs lexical split; 95% CIs |
| [BASELINES.md](BASELINES.md) | Reproducible baseline harness. | S1 | main | $0 cap; written vs spoken WER kept separate |
| [CONTROLS.md](CONTROLS.md) | Coding/dictation false-insertion controls. | S1 | main | Project context 38/100 negatives, 21/25 positives; empty 0/100, 3/25 |
| [SYNTHETIC.md](SYNTHETIC.md) | S1 synthetic coding dictation corpus. | S1 | main | Tag spend $0.0547 (cap $5) |
| [SYNTHETIC2.md](SYNTHETIC2.md) | S2 harder synthetic dictation. | S2 | main | $0; ASR metrics unmeasured by data worker |
| [USER_DICTATION3.md](USER_DICTATION3.md) | S3 real user dictation corpus (Handy/Spokenly/Wispr). | S3 | main | 716 clips, 5.528 h; DEV 639 / TEST 77; 396 with prior context |
| [USER_REVIEW3.md](USER_REVIEW3.md) | 40-clip local user review pack + gold rescore. | S3 | main; gold pending | 40 clips, ~5 controls; dev/test 37/3, 535.26 s |
| [AMI_POOL.md](AMI_POOL.md) | Cached AMI real-human mining pool. | S2 | main | — |
| [LECTURE_POOL.md](LECTURE_POOL.md) | MIT OCW lecture candidate pool. | S2 | main | 2050 clips, 695 positive groups (33.9%), 952 targets |
| [TALK_POOL.md](TALK_POOL.md) | S2 public-talk pool. | S2 | main | — |
| [HARD_HUMAN.md](HARD_HUMAN.md) | Hard real technical speech mining. | S2 | main, data pending | — |

---

## Latency and performance

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [LATENCY2.md](LATENCY2.md) | S2 eager startup + live context latency. | S2 | main | Cold 4470.98/7892.68 ms → eager warm 677.17/1054.37 ms; first warm 1146 ms |
| [MODEL_RESIDENCY.md](MODEL_RESIDENCY.md) | (also under ASR) residency latency. | S1 | main | Resident p50/p95 377/1035 ms; cold 2471/4466 ms |
| [STREAMING3.md](STREAMING3.md) | (also under ASR) streaming latency. | S3 | main | Tail commit 65.7%; p50 table by stratum |
| [results/PERFORMANCE_RELEASE.md](results/PERFORMANCE_RELEASE.md) | (also under results) | S1 | main | Fresh p50/p95 2235/3051 ms; 9/12 cached <1500 ms |
| [results/WARM_HTTP.md](results/WARM_HTTP.md) | (also under results) | S1 | main | Steady p50/p95 409/1285 ms, 6/7 <1500 ms |
| [analytics/latency.md](analytics/latency.md) | Cross-path latency synthesis + targets. | S3 | branch-only `w/s3-an-latency` | Local streaming stop p50 643 ms; product local E2E p50 1254 ms; pinned fast tail ~587–596 ms vs Lite ~1429 ms |

---

## Analytics (co-lead `w/s3-an-*`)

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [analytics/audio.md](analytics/audio.md) | Dead air, level, noise in the user's real recordings. | S3 | branch-only `w/s3-an-audio` | Trim opportunity 2.14% of duration; speech ratio 0.465; RMS p50 −37.72 dBFS; SNR p50 12.82 dB; p50 13.3 s |
| [analytics/handypp.md](analytics/handypp.md) | Handy baseline: Whisper large-v3 + Haiku post-processing. | S3 | branch-only `w/s3-an-handypp` | 676 rows; 31% unchanged / 69% changed; tech-term touch 19%; meaning-change risk 18% |
| [analytics/latency.md](analytics/latency.md) | (also under latency) latency synthesis. | S3 | branch-only `w/s3-an-latency` | See latency group |
| [analytics/market.md](analytics/market.md) | Market/incumbent analysis, positioning. | S3 | branch-only `w/s3-an-market` | 7 incumbents compared (Wispr Flow, Superwhisper, Spokenly, Aqua, Willow, MacWhisper, VoiceInk) |
| [analytics/modelwatch.md](analytics/modelwatch.md) | OpenRouter dictation-model watchlist + pricing. | S3 | branch-only `w/s3-an-modelwatch` | Flags `mai-transcribe-2` $0.10/s vs `mai-transcribe-1.5` $0.36/s; gemini-3.5-flash-lite $0.30/1M |
| [analytics/t3usage.md](analytics/t3usage.md) | How the user actually uses T3 Code. | S3 | branch-only `w/s3-an-t3usage` | Msg length p50 121 chars; 74% same-thread, 88% same-project; 15.2 msgs/active day |

---

## Research ideas (`docs/ideas/`)

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [ideas/wildcard.md](ideas/wildcard.md) | S2 wildcard: generative resolver fresh validation. | S2 | main | Fresh 225/237, FA4, WER 3.92%; frozen TEST 46/58 (79.31%), FA0 |
| [ideas/wildcard-round2.md](ideas/wildcard-round2.md) | Round-2 fresh validation + lazy product API. | S2 | main | Full method table; Sol 225/237 vs Flash 161/237 |
| [ideas/wildcard-validity.md](ideas/wildcard-validity.md) | Validity/memorization check on wildcard. | S2 | main | 21/219 strictly-earlier contexts; memorization 0/20; 208/219 excluding 18 |
| [ideas/wildcard-api.md](ideas/wildcard-api.md) | Lazy opt-in generative resolver API. | S2 | main | Cumulative $3.50 tag |
| [ideas/acoustic-verify-round1.md](ideas/acoustic-verify-round1.md) | Local acoustic verification, balanced replay. | S2 | main | 28/58 FA1 WER 14.09% vs 19/58 baseline |
| [ideas/acoustic-verify.md](ideas/acoustic-verify.md) | Fresh validation summary for the same. | S2 | main | Acoustic only 139/237 FA14 WER 7.85%; +saved Luna 141/237 FA13 |
| [ideas/context-theory.md](ideas/context-theory.md) | Context-side speech repair research. | S2 | main | 23/58 (39.66%) FA1 vs local 19/58; catalogues absent/never-offered targets |
| [ideas/context-union.md](ideas/context-union.md) | Audio/phone union operational round 2. | S2 | main | 29/58 FA1 TEST55; fresh219 147/237 FA15 |
| [ideas/d-controls.md](ideas/d-controls.md) | False-insertion stress set (text only). | S3 | main | Identity 632/632 unchanged; strict 302/302 traps flagged, lenient 48/302 |
| [ideas/m-research.md](ideas/m-research.md) | S4 research memo: fast, safe contextual dictation. | S4 | branch-only `w/s3-m-research` | Plan (E1–E4); target ≤1.5 s p50, ~0 wrong insertions |
| [ideas/m-openrouter-asr.md](ideas/m-openrouter-asr.md) | OpenRouter ASR catalogue with pricing/features. | S3 | branch-only `w/s3-m-research` | Per-model table (scribe-v2, nova-3, gpt-4o-transcribe, whisper-large-v3) |
| [ideas/m-appdicts.md](ideas/m-appdicts.md) | App-dictation vocab extraction. | S3 | branch-only `w/s3-m-appdicts` | Reads private config copies on D: only |
| [ideas/c-micux.md](ideas/c-micux.md) | T3 mic fork UX design notes. | S3 | branch-only `w/s3-c-micux` | — |
| [ideas/c-miner.md](ideas/c-miner.md) | (also under lexicon) | S3 | branch-only `w/s3-c-miner` | — |
| [ideas/c-spoken.md](ideas/c-spoken.md) | (also under lexicon) | S3 | branch-only `w/s3-c-spoken` | — |
| [ideas/d-vocab.md](ideas/d-vocab.md) | (also under lexicon) | S3 | branch-only `w/s3-d-vocab` | — |
| [ideas/g-dutch.md](ideas/g-dutch.md) | Dutch accent + code-switching candidate keys. | S3 | branch-only `w/s3-g-dutch` | — |
| [ideas/group-A.md](ideas/group-A.md) | Group A (local decode-time) running checkpoint. | S3 | branch-only `w/s3-ga-summary` | WIP; final pending |
| [ideas/group-B.md](ideas/group-B.md) | Group B (local user-voice synthesis) checkpoint. | S3 | branch-only `w/s3-gb-summary` | 5 conditioning clips 7.26–10.08 s; quality unmeasured |
| [ideas/group-C.md](ideas/group-C.md) | Group C (one-shot contextual audio JSON) checkpoint. | S3 | branch-only `w/s3-gc-summary` | Group cap $6 (models $3/speed $2/safety $1) |
| [ideas/group-C-models.md](ideas/group-C-models.md) | Group C model sub-experiment. | S3 | branch-only `w/s3-gc-models` | Experimental only |

---

## Team, process, release ops and reviews

| Doc | What it is | Sprint | Status | Key numbers |
|---|---|---|---|---|
| [TEAM.md](TEAM.md) | Team rules: worktrees, venv, GPU/spend, storage, finishing. | S1–S3 | main | — |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Alpha architecture, owned directories, metric definitions. | S1 | main | — |
| [PLAN.md](PLAN.md) | S1 5-hour alpha build plan + staffing. | S1 | superseded by SPRINT2/SPRINT3 | Hard stop 21:20 |
| [SPRINT2.md](SPRINT2.md) | S2 brief: north star, workstreams, budget. | S2 | superseded by REPORT2 | S2 target ≤$15 |
| [SPRINT3.md](SPRINT3.md) | S3 brief: R/S/T/U/V/W/X/Y workstreams, budgets, final report spec. | S3 | main, active | Stop→editable ≤1.5 s p50; ≤$35 sprint |
| [STATUS.md](STATUS.md) | S3 progress snapshot (19:08). | S3 | superseded by REPORT3 / stale | 45/55 gate (denominator typo); local p50 0.643 s |
| [BRANCH_CLOSURE.md](BRANCH_CLOSURE.md) | Historical branch closure audit. | S1 | main, historical | $0 |
| [WORKER_CLOSURE.md](WORKER_CLOSURE.md) | Root closure, build 96352cb frozen. | S1 | main, historical | Final spend $2.25649741444 |
| [LINT.md](LINT.md) | Mechanical lint cleanup. | S1 | main | $0 |
| [TEST_ISOLATION.md](TEST_ISOLATION.md) | Offline test lock isolation. | S1 | main | — |
| [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) | Alpha release gate for a specific commit. | S1 | main, S1-scoped | Preserves WARM_HTTP/WEB console evidence |
| [RELEASE_AUDIT.md](RELEASE_AUDIT.md) | Release artifact build/install audit. | S1 | main | — |
| [RELEASE_PRIVACY.md](RELEASE_PRIVACY.md) | Independent release privacy review. | S1 | main | $0 |
| [CONFIG_PORTABILITY.md](CONFIG_PORTABILITY.md) | Config portability implementation + audit. | S1 | main | — |
| [PROVENANCE_PORTABILITY.md](PROVENANCE_PORTABILITY.md) | Frozen provenance portability review. | S1 | main, partly historical | $0 |
| [RUNTIME.md](RUNTIME.md) | Runtime doctor, ledger inventory. | S1 | stale | Ledger ~$0.363371 at capture (later $2.2565) |
| [RUNTIME_INSTALL.md](RUNTIME_INSTALL.md) | Windows ONNX Runtime install notes. | S1 | main | — |
| [RUNTIME_READINESS.md](RUNTIME_READINESS.md) | Pre-repair runtime readiness (read-only). | S1 | main | GPU RECORD 325/325 hashes |
| [FINAL_APP_FIXES.md](FINAL_APP_FIXES.md) | Final application fixes. | S1 | main | $0 |
| [FINAL_APP_REVIEW.md](FINAL_APP_REVIEW.md) | Independent final app review. | S1 | main | $0 |
| [FINAL_CONSOLE_CHECK.md](FINAL_CONSOLE_CHECK.md) | Independent final console verification. | S1 | main | 31/31 DOM/HTTP assertions per viewport (62 total) |
| [APP_SAFETY.md](APP_SAFETY.md) | App shutdown/abort safety fixes. | S1 | main | $0 |
| [REVIEW3.md](REVIEW3.md) | S3 independent offline review (contracts/tests). | S3 | main; one number stale | 2992 passed/3 skipped; cites gate 44/85 (pre-fix) |
| [REVIEW_ACOUSTIC2.md](REVIEW_ACOUSTIC2.md) | Independent acoustic review round 2. | S1 | main, closed | Pilot 30/30 WAV hashes; CPU/CUDA parity 10/10 |
| [REVIEW_APP2.md](REVIEW_APP2.md) | Independent app review round 2. | S1 | main | $0 |
| [REVIEW_APP3.md](REVIEW_APP3.md) | Independent app review round 3. | S1 | main | $0 |
| [REVIEW_ASR_CONTEXT.md](REVIEW_ASR_CONTEXT.md) | ASR + context integration review. | S1 | main | Native G2P 7/7 |
| [REVIEW_CORE.md](REVIEW_CORE.md) | Shared-contract (budget/lock) review. | S1 | main | $0.06 dispatch/settle cases |
| [REVIEW_DATA.md](REVIEW_DATA.md) | Data artifact + metric validity review. | S1 | main | $0 |
| [REVIEW_DECODER3.md](REVIEW_DECODER3.md) | Fusion/acoustic/LLM decoder review 3. | S1 | main | 0/10→2/10 pilot terms |
| [REVIEW_EVAL.md](REVIEW_EVAL.md) | Benchmark integrity review. | S1 | main | Found silent-audio TermAcc 1.0, pooled 333.33 bug |
| [REVIEW_EVAL_DATA2.md](REVIEW_EVAL_DATA2.md) | Evaluation/data review round 2. | S1 | main | Silent/scripted: TermAcc 2/3, TermFA 1/3, WER 1/8 |
| [REVIEW_FINAL_APP_R2.md](REVIEW_FINAL_APP_R2.md) | Final app review round 2. | S1 | main | $0 |
| [REVIEW_FUSION_DECODER.md](REVIEW_FUSION_DECODER.md) | Fusion/decoder integration review. | S1 | main | ASR 2/8, 0 FA, WER 4.38%; no-phone 4/8 but 0.60 FA/utt |
| [REVIEW_MATCHED_DECODER.md](REVIEW_MATCHED_DECODER.md) | Matched-decoder review. | S1 | main | ASR 22/234 FA8 WER 50.84%; aliases 129/234 FA18 WER 39.68% |
| [REVIEW_REPORT.md](REVIEW_REPORT.md) | Independent report audit. | S1 | main | Spend $2.25649741; prod holdout 45/140 vs full 52/234 |
| [REVIEW_WEB_CONSOLE.md](REVIEW_WEB_CONSOLE.md) | Independent web console review. | S1 | main | 16/20 Good; 2 P1 + 1 P2 |
| [REVIEW_WEB_SECURITY.md](REVIEW_WEB_SECURITY.md) | Independent web security review. | S1 | main, R1 closed | $0 |

---

## Contradictions and stale docs

Found by cross-reading the tables above. "Owner" = the branch/worker that should fix.

1. **Gate recall on private61: 44/85 vs 45/85.** [REVIEW3.md](REVIEW3.md) (18:48)
   retains **44**/85; [PROPOSAL_GATE3.md](PROPOSAL_GATE3.md) L94–95 explains a
   post-review safety fix moved it to **45**, which is what
   [REPORT3.md](REPORT3.md) and [STATUS.md](STATUS.md) report. *Not a live
   contradiction* — REVIEW3 captures the pre-fix value. Flag so the final report
   cites 45 only. Also **STATUS.md writes "45/55"**, but the cohort denominator is
   **85 targets** (61 clips); it should read 45/85. Owner: lead / REPORT3.
2. **Balanced TEST55 "best local" TermAcc: 24/58 vs 28/58 vs 29/58.**
   [HYBRID2.md](HYBRID2.md) 24/58, [REPORT2.md](REPORT2.md) and
   [ideas/acoustic-verify-round1.md](ideas/acoustic-verify-round1.md) 28/58,
   [ideas/context-union.md](ideas/context-union.md) 29/58. Same benchmark, three
   different frozen policies; easy to misquote as one number. Always name the policy.
   Owner: lead when merging S2 idea docs into REPORT3.
3. **Spend totals disagree across docs.** [RUNTIME.md](RUNTIME.md) ~$0.363371,
   [REVIEW_CORE.md](REVIEW_CORE.md) small per-call figures, but
   [WORKER_CLOSURE.md](WORKER_CLOSURE.md) / [results/REVIEW_REPORT.md](results/REVIEW_REPORT.md)
   settle at **$2.25649741**. RUNTIME is an earlier snapshot → **stale**. S3 adds a
   separate ledger ($6.95 start, $0.803 net at checkpoint) in REPORT3/STATUS.
4. **Public 225/237 vs private 55/85 Sol accuracy.** These are different corpora
   (public synthetic 237 targets vs private61 synthetic voices from T3 messages).
   REPORT3 warns the public number carries memorization risk; do not quote 225/237
   as user-voice accuracy. Owner: REPORT3.
5. **Raw Whisper TermAcc on the T3_CONTEXT 11-clip set: 6/11 vs 7/11.**
   [T3_CONTEXT.md](T3_CONTEXT.md) reports raw 6/11 and the fusion replay 7/11;
   the sentence "identical results" invites misreading. Not a data conflict, but
   the doc should separate raw vs fused explicitly.
6. **Fresh219 "raw" WER is consistent (553/4904 = 11.28%)** across REPORT2,
   wildcard-round2 and TRAINING2 — no conflict, noted so nobody "fixes" it.
7. **Stale whole docs:** [PLAN.md](PLAN.md), [REPORT.md](REPORT.md),
   [BRANCH_CLOSURE.md](BRANCH_CLOSURE.md), [WORKER_CLOSURE.md](WORKER_CLOSURE.md),
   [RUNTIME.md](RUNTIME.md), [STATUS.md](STATUS.md), [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md),
   the S1 `REVIEW_*` round-one records, and [MODEL_RESIDENCY.md](MODEL_RESIDENCY.md)
   residency timings all describe the S1/S2 state; read them as history, not current
   truth. Live docs are QUICKSTART/Sprint3/REPORT3 and the S3 `*3.md` files.
