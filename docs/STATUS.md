# Sprint 2 status

- **2026-10-13 17:25 CEST:** Main is pushed through `f1f5930`; latest integrated context/evaluation/data checks: **206 passed, one skip**, following **378 app/context/security passes, two skips**. Default T3 collection now uses indexed live SQLite `mode=ro`, `query_only`, 25 ms busy timeout and a two-second cancellation budget. Five actual explicit-thread reads took **20.8–32.8 ms**, with no database copies. A temporary WAL writer committed while a reader remained open. Background prepared bundles and selected-composer sessions are integrated; hotkey-path timing is being measured separately.
- Hard-real mining replaces the easy-cohort headline: initial frozen pool **1,615 clips**, first **65 successful raw Whisper calls / six eligible lexical-error clips**. Case/spacing-only errors and questionable captions are separate. Six advanced lectures add roughly 2,556 candidate groups; larger AMI and a third public speech pool are underway. Context and source/speaker splits are frozen before ASR selection. GPU priority belongs to this mining run.
- Complete matched easy MIT TEST50: local Whisper **50/51 hits, FA0, WER2.43%**, ASR p50/p95 **0.472/0.856 s**; Gemini **46/51, WER13.04%, 48/50 successful**, successful FA0 but two failures make overall FA unknown, p50/p95 **12.804/29.034 s**. Recovered local DEV50 is **55/57, FA0, WER6.69%**, no policy gain. This cohort has almost no correction opportunity.
- Retained models plus precollected repo context measured warm human HTTP p50/p95 **0.728/1.549 s**, eight repeated requests; cache-hit six alone **0.677/1.054 s**. Full refresh remains slower. Ledger remains **$2.57762408994**, sprint increase **$0.3211266755**, including two unresolved cloud reservations. Hard-case LLM evaluation has a new **$2 cumulative tag cap**. OpenAI/Jev keys remain absent. New CPU training and ranking recovery workers are active; existing trained artifacts remain immutable.

- **2026-10-13 16:50 CEST:** Main includes live T3 context/HTTP/hotkey flow, retained CPU ranking, eager warmup, optional cloud ASR, current structured LLM resolver, opt-in decisions/training, console A/K review and isolated T3 mic patch. Recent integrated checks: 376 passes plus one fixture mismatch fixed; 78 follow-up checks pass. Remaining full-suite verification follows final integration.
- New data: MIT human lectures **100 clips / 108 targets**, source/lecturer split DEV50/TEST50; AMI **60** existing-source diagnostic clips; harder synthetic **96** clips. Human TEST50 Whisper: **50/51 target hits, FA0, WER25/1028 (2.43%)**, no decision correction opportunities. DEV retained 16 admission failures; recovery is pending.
- Matched first20 human TEST cloud: **19 successes, one timeout; 18/20 target hits, WER68/426 (15.96%)**, successful FA0/overall FA unknown; client p50/p95 **12.745/18.351 s**. Local same20: 20/20, FA0, WER11/426. Cloud expansion to TEST50 is running. New LLMs on synthetic DEV56: 10/10 targets, FA0; no client p95 under 1.5 s.
- Actual T3 database is about **2 GB**: lead cold capture failed after 75 s, next succeeded in 12.5 s; worker copied-state warm refresh was 455 ms. This is not satisfactory hotkey latency. Follow-up workers are implementing bounded copy/cancellation, background fresh-context caching, and a direct selected-composer context session for the separate fork.
- Authoritative ledger at 16:50: **$2.57762408994**, including unresolved reservations; sprint increase **$0.3211266755**. OpenAI remains skipped without a key. GPU latency window 16:50–17:00 reserved; models/data remain on D:, original T3 state and installed app untouched.

- **2026-10-13 16:15 CEST:** Sprint 2 running from `34f2c40`, with 14 GPT-6.1 Sol workers in isolated `w/s2-*` worktrees. Priority: T3 live context, real human technical speech, ranked context, then models/cloud ASR, decisions/training and latency/UX. Build stop 21:30; final REPORT2/STATUS merged and pushed by 21:50.
- Starting authoritative OpenRouter ledger: **$2.25649741444**; sprint additional target <= $15, total cap $20. OpenRouter key present; OpenAI key absent (backend will be implemented and skipped). CUDA available. Initial paid-call caps: models $3, cloud $4, decision $0.75; others $0.
- Baseline offline suite running; failures observed before sprint changes and being diagnosed. Sprint 1 remains historical: production synthetic holdout 52/234 target hits versus raw 22/234; no new human coding/live-context quality claims yet.
- T3 data and installed app are read-only. Models, data, snapshots and experiments stay on D:. Separate T3 mic-button clone is a stretch and must use isolated runtime state.
- Active worker/task registry: [SPRINT2_WORKERS.json](SPRINT2_WORKERS.json). No sprint 2 measurements ready yet.

## Historical sprint 1 status

- 20:09 CEST: Main 4ab1adc includes the local browser console and wheel assets;
  latest full offline suite: 1405 passed, one Windows privilege skip. Independent
  wheel/editable audits passed all seven packaged assets and origin/token/CSP
  checks. Three console edge cases are assigned to web-hardening.
  Full 171 repo-held-out Whisper replay: raw 22/234 targets, stand-in formatting
  129/234, production formatting 52/234; zero incremental phone gains. WER
  815/1603 -> 636/1603 stand-in or 765/1603 production; new false terms 10 or 4
  within matched context inventories. Parakeet results remain separately reported.
  Full human audit verifies 240 LibriSpeech and 160 AMI cached predictions;
  WER 3.004% and 8.118%, no formatting changes. Actual warm HTTP remains partial.
  Latest authoritative spent_usd at 19:56: $2.25649741444. Compatibility replay
  adds zero spend and preserves original frozen results. Active: baseline closure,
  decoder controls, report draft/review, console fixes, final bounded Turbo trie
  run. Completed experiments and audits are queued for tested integration.
  Manual microphone/paste and unseen human coding voice remain unverified.

- 16:40 Scaffold, contracts and plan committed. Lead agent starting.

- 16:42 CEST: All nine wave-1 workers launched in isolated branches (asr, phonetics,
  context, data-public, data-synth, eval, resolver, app, decoder); fusion started early
  as worker ten. Assigned OpenRouter caps: synth $5, resolver $2, decoder $4;
  remaining workers $0. Task IDs are in SPRINT_WORKERS.json. Shared environment
  installation still active; Python 3.12 available, torch not installed yet.
  Lead is hardening spend accounting and audio conversion, then verifying CUDA.
  No results yet; no paid calls observed yet. Build cutoff 21:20; report due 21:40.

- 16:48 CEST: Lead shared-contract fixes pass 12 offline regression tests in a
  temporary test venv on D:. Spend guard now serializes paid requests, checks a
  conservative reservation against the budget before dispatch, retains unknown
  costs after timeouts, and refuses corrupted accounting. Integer stereo/unsigned
  PCM normalization fixed. Reported spend $0.00. Main CUDA install still active.

- 17:18 CEST: All nine wave-1 components plus fusion and the baseline harness are
  merged and pushed. Validation: 451 passed, 1 Windows symlink skip, 54 subtests.
  Shared review findings are fixed. Public corpus: 840 records / 560 unique WAVs,
  including 400 real recordings (LibriSpeech 240, AMI 160, ContextASR 120,
  HearInContext 320 paired records). Synthetic corpus: 269/600 at 17:17; pilot 30 ready.
  First real decoder check: six dev utterances, 5/16 terms and WER 0.3133, unchanged
  by n-best rescoring. Recognized-phone and GPU trie experiments remain pending.
  Resolver comparisons are constructed fixtures, not acoustic benchmark results.
  Active work: ASR runtime/CUDA smoke, phonetics acoustic smoke, real baselines,
  context hardening, eval/data audits, synthetic generation and negative controls.
  CUDA package sync still progressing; real Whisper CPU smoke now available.
  Latest component spend totals sum to ~$0.05; authoritative total: llm.spent_usd().
  Next: review fixes and held-out phoneme/decoder comparisons. Cutoffs unchanged.

- 17:48 CEST: Full synthetic corpus frozen: 600 clips, 420 dev / 180 repo-held-out
  test, 985 target entries, eight voices, 48.95 minutes. Pilot overlaps full requests
  and is exploratory only; final held-out selection excludes pilot overlaps.
  Negative controls: 250 clips / 125 distinct utterances, clean/noisy pairs.
  Actual tiny.en CPU project hints: 21/25 positive hits, 38/100 negative insertions,
  versus unhinted 3/25 hits and 0/100 insertions. This is a clear precision tradeoff.
  Pilot CPU large-v3-turbo dev: plain TermAcc 0.2308 / WER 0.2419 / FA 0.1429;
  legacy aliases 0.6923 / 0.1210 / 0.2857; bounded16 hints 0.5385 / 0.1492 / 0.0476.
  Default64 hint run failed on five rows with position-448 errors; incomplete results
  are preserved. ASR owner is fixing token bounds. Acoustic phones ready for all
  30 pilot WAVs via verified-vocabulary ONNX CPU export: median warm 1782.92 ms,
  diagnostic eSpeak PER 12.15%; real Torch/ONNX parity and GPU remain unmeasured.
  Eval reference leakage and aggregation validation fixed; suite 508 passed before
  remaining review integration. Conservative fusion guard and decoder span fixes
  underway, plus resolver precision experiment. CUDA sync was restarted externally
  at 17:15 (uv-sync2.log); still active. One worker failed on provider capacity and
  was re-delegated with preserved downloads/CPU measurements. Total spend remains
  well below $1; next update records authoritative ledger total. Build continues.

- 18:18 CEST: Shared venv complete (torch 2.11.0+cu128); both ASR CUDA smokes
  passed. Five-second single-clip warm medians: Whisper 407 ms, Parakeet 70 ms;
  cold adapters 14.2 s / 23.4 s. Phones GPU median 588 ms / p95 790 ms; ten outputs
  matched the ONNX export exactly over 661 units. Models released; baseline lane open.
  ASR hint lists now bounded by 192 combined BPE tokens; auto CPU/workspace/cleanup
  fixes merged. ORT CPU/GPU wheels pinned to working 1.24.4; no sync during active jobs.
  Context hardening, cached app worker and public collision/provenance fixes merged;
  combined tests: 621 passed before ASR additions. Safer fusion defaults frozen:
  exploratory pilot 12/49 -> 31/49 terms, but zero gain from actual phones over aliases.
  Controls TEST preserves 0/54 negative insertion with 2/15 positive restorations;
  prior test exposure is disclosed. Real production-context coverage is 558/985
  vs stand-in 985/985, confirming target-selection bias. Paired 600-row production
  view ready; final holdout excludes nine pilot overlaps (171 rows / 234 targets).
  Resolver control experiment cost $0.1916924 and still has false insertions;
  source/builder/proposal failures retained. Active: large paired baseline runs,
  decoder real experiments, acoustic/app reviews, pronunciation diagnostics,
  performance protocol, paired scorer fixes and noise robustness. Cutoffs unchanged.

- 18:46 CEST: Real-phone ONNX/CUDA evidence, frozen conservative fusion, runtime
  doctor, app hints-OFF/annotations, pronunciation opt-in and real decoder round 2
  merged and pushed. Decoder integration suite: 848 passed before later additions.
  Pronunciation DEV enrichment changes no target ranks or saved ASR outputs;
  default remains OFF. Acoustic failure tensor-lifetime/probability fixes merged;
  production-context and paired-scoring integrations undergoing final checks.
  Real controls DEV56 (10 positives/46 negatives) now has independent timed ASR
  and phones: all 80 guarded acoustic settings tie at 3/10 hits, zero false terms,
  WER 11/387; strict defaults retained, no demonstrated acoustic gain. Tiny pilot
  phone+LLM test 3/10 terms versus lexical+LLM 4/10; synthetic/exposed limitations
  retained. Actual GPU app per-clip release misses latency target: Whisper cached
  p50/p95 2471/4466 ms on 12 DEV clips; HTTP/resident cohorts face lock contention.
  Explicit warm interactive model lifetime is being implemented with owner-thread
  cleanup; no performance claim until measured. Active: baselines, fusion acoustic,
  decoder controls, performance GPU, decoder review, runtime install audit, error
  analysis, model residency and actual BPE transport audit. Main safety/clipboard
  fixes and independent reviews queued. Authoritative spent_usd(): $0.384785635.
  No founder voice recordings found. Build continues to 21:20; report due 21:40.

- 19:16 CEST: Safety and independent acoustic/eval/app reviews integrated;
  latest pushed suite: 1232 passed, one Windows privilege skip, 54 subtests.
  Explicit serve/desktop --warm-model merged with owner-thread cleanup; default
  remains OFF. GPU diagnostic cached p95: Whisper 1035 ms, Parakeet 898 ms,
  versus per-clip release 4466/8529 ms; fresh context still exceeds 1.5 seconds.
  Production warm HTTP partial: seven steady Whisper requests p95 1285 ms,
  cold first use 22088 ms; Parakeet timeout and missing cohorts retained. Both
  children exited gracefully and lock release verified; baseline pause removed.
  Nonpilot coding DEV64: ASR 23/115 terms -> aliases/phones 74/115; all 51 gains
  are formatting, zero acoustic changes; false terms 5 -> 7. Frozen 46 negatives
  remain insertion-free. New turbo controls TEST69: all methods 9/15 hits,
  zero false terms, WER 14/468. Full 171 repo holdout cleared after numeric and
  fixed ordinary-context catalog freezes; results pending. Actual BPE transport
  corrected top64 target coverage to production 109/985 vs stand-in 522/985;
  top16 remains 46/985 vs 213/985. Report draft committed on worker branch.
  Active: baseline GPU, decoder controls/boundary fixes, fusion cohort reporting,
  resolver model comparison, browser console, report evidence, full human CPU
  benchmark, browser security review, offline GPU-lock test isolation. Browser
  API bridge integrated; tests ongoing. Authoritative spent_usd(): $1.165871411
  (includes reservations); no new manual microphone/paste acceptance evidence.

- 20:36 CEST: All inference workers have finished and native processes exited.
  Main pushed through d91891e with baseline full inventories and matched decoder;
  latest full offline suite 1717 passed, three Windows privilege skips. Completed
  human400, resolver model/compatibility, warm HTTP partial, wheel audit, visuals,
  and early report draft are integrated. Console fixes and independent closure
  are integrated: 35 Node assertions, 74 final desktop/mobile browser assertions,
  synthetic streams/contexts all closed; manual hardware remains unmeasured.
  Matched research171: aliases 129/234 targets, FA18, WER636/1603; no-phone LLM
  140/234, FA32, WER602/1603; phone LLM136/234, FA20, WER620/1603. Phone guidance
  reduces total FA by12 (13 removed, one new), loses four targets and worsens WER
  versus its matched ablation. Deterministic fusion still has zero phone gain.
  Final Turbo trie attempt: native crash before any DEV rows; bounded CUDA sanity
  passed, loader memory preflight rejected; no winner or TEST, no efficacy claim.
  Physical GPU lock confirmed free and pause released. Public Whisper32 remains
  interrupted partial; verified Parakeet400 stays headline. Authoritative global
  spent_usd at20:31 $2.25649741444. Active work: report reconciliation/review,
  app fix review, auditor portability fixes, branch/privacy closure. Final runtime
  repair waits for all target users to stop. Build cutoff21:20/report21:40 unchanged.

- 21:05 CEST: Final task audit: 85 terminal tasks across79 worker threads,
  84 completed/one failed-and-recovered; zero queued/executing follow-ups. All
  model children and owned browser/mock servers are closed. Main pushed through
  d9bfb1a; full suite1980 passed/three privilege skips/one known P3 xfail before
  the already-tested cancellation follow-up is applied. Final report/release/
  branch audit handoffs are merged locally and undergoing full checks.
  Portable config defaults are wired and tested; ENV override and D: storage
  preserved. Unfrozen audit profiler now classifies package frames independently
  of the checkout folder name; recorded source hashes stay strict. Human400 is
  historical producer evidence: current config changed after that frozen plan,
  so the earlier replay is not described as post-config verification.
  Final cancellation and extension-error privacy fixes are ready with429 prior
  review cases plus new guards passing. Remaining root steps: integrate them,
  installed-wheel audit, stop target users and repair CPU/GPU ORT ownership,
  final spend/report/branch closure. Build stop21:20/report21:40 retained.

- 21:31 CEST: Build closed on96352cb before21:20; reporting only afterward.
  Post-repair full suite2022 passed/three privilege skips/54 subtests, zero xfails.
  All branch heads are ancestors of main; audited historical closure retained an
  identical tree. All85 task records terminal, no queued child runs. Offline
  shared ORT repair passed: CPU/GPU/import1.24.4, all325 GPU hashes match, CPU
  Identity passes. Fresh CUDA Identity profiling proves CUDA kernel execution
  with fallback disabled; Torch2.11.0+cu128 CUDA available. Current wheel210656
  bytes/82members/81hashedRECORD entries; seven latest assets and source/wheel
  security/CLI probes pass. Final HEAD/index432-file and wheel privacy scans
  find zero unexpected findings. Authoritative spent_usd21:24 $2.25649741444.
  Final REPORT/checklist updated; full-tree Ruff13 documented findings remain.
  Manual mic/paste, unseen human coding and complete warmHTTP acceptance remain
  unmeasured. Historical400-human producer results retain frozen identities;
  no post-config/runtime full-human replay is claimed.
