# Paired coding heldout171 measurements

Fixed DEV numeric policy; v2 vocabulary release before TEST. $0 paid calls. All 171 rows and 234 targets retained per view, including 94 production targets absent from context. Numeric freeze: 17:02:56Z; vocabulary release: 17:11:39Z on 2026-10-12. No TEST tuning.

Whisper large-v3-turbo, beam 5, CUDA float16; hints cap 16:

| Method | Stand-in WER | Stand-in TermAcc | Production WER | Production TermAcc |
|---|---:|---:|---:|---:|
| plain | 50.84% | 9.40% | 50.84% | 9.40% |
| hints | 42.42% | 13.68% | 45.48% | 10.68% |
| aliases | 39.68% | 55.13% | 47.72% | 22.22% |
| fusion | 39.68% | 55.13% | 47.72% | 22.22% |
| hints+aliases | 32.94% | 51.71% | 43.29% | 20.51% |
| hints+fusion | 32.94% | 51.71% | 43.29% | 20.51% |

Parakeet TDT 0.6B v3, CUDA, unquantized FP32, chunk 20; ASR hints are unsupported:

| Method | Stand-in WER | Stand-in TermAcc | Production WER | Production TermAcc |
|---|---:|---:|---:|---:|
| plain | 52.34% | 5.98% | 52.34% | 5.98% |
| aliases | 38.99% | 58.12% | 48.53% | 20.51% |
| fusion | 38.99% | 58.12% | 48.53% | 20.51% |

Stand-in context is target-selected. Production context comes from collect(repo). These synthetic TTS scores do not establish human coding performance. Both plain hypotheses are identical; higher production TermFA partly reflects different scoring vocabulary. All targets remain in denominators.

Fusion hypotheses equal aliases on every row for both engines and context views, including Whisper with ASR hints. No incremental acoustic gain was observed. Fixed hint cap16 is smaller than the top64 coverage audit; whole600 coverage is985/985 versus558/985, top64 757 versus184, cap16 213 versus46 before tokenizer limits. Production's 285 rows with 427 absent-context targets were preserved across the full600 views.

Native ASR and independently recognized phones use the exact DEV64 frozen source/model/dependency identities. The current conservative fusion consumer is separately fingerprinted; the native source archive is verified before load. Acoustic stage caches are reused by encoded WAV SHA256; hint caches include full context. All row logs retain base hypotheses, word timings/probabilities and real alternatives.

Quality replays have zero fresh E2E coverage. Warm-session ASR timings exclude recorded session startup/cleanup. Independently measured cache-off GPU pipelines on three fixed nonpilot DEV clips, with no resident warm session, include preparation, native model load/release and processing; CLI startup and scoring are excluded:

| Whisper method | Mean complete pipeline | RTF | Fresh rows |
|---|---:|---:|---:|
| plain | 2.755 s | 0.447 | 3 |
| hints | 2.413 s | 0.392 | 3 |
| aliases | 2.940 s | 0.477 | 3 |
| fusion | 6.343 s | 1.030 | 3 |

This small latency cohort includes first phone-model load and shared-machine contention; it does not establish population latency. The larger paired quality matrix reuses genuine acoustic intermediates and is not a fresh end-to-end benchmark.

Evidence root: `D:/contextvoice-data/runs/baselines-real/`. Whisper: `paired-coding-test171-comparison.json`, `paired-heldout171-whisper-{quality,hints,cumulative}/report.json`; Parakeet: `paired-heldout171-parakeet-quality/report.json`; latency: `coding-dev3-whisper-gpu-uncached/report.json`. Complete unhinted timed-ASR/phone handoff: `coding-heldout171-acoustic-ready.json`; exact producer source archive/protocol: `pinned-acoustic-producer-source.zip`, `coding-pinned-producer-protocol.json`, `parakeet-pinned-producer-protocol.json`.

Controls TEST69 is an exposure-disclosed diagnostic; all 30 pilot rows are development/smoke. The separate171 cohort excludes all pilot and DEV normalized written/spoken requests, audio SHA256s and IDs, audited in `full-heldout-all-dev-eligibility.json`. Repository contexts were seen in pilot smoke; the requests/audio are held out. Native Parakeet acoustics cover DEV420+TEST171; nine exposed pilot-overlap smoke rows remain unmeasured for Parakeet. Whisper covers all600 frozen coding rows, with the nine overlap rows explicitly separated from TEST.

The independent [full human-data audit](C:/Users/senni/contextvoice-wt/public-human/docs/results/PUBLIC_HUMAN_FULL.md) validates all400 LibriSpeech/AMI cached ASR records and800 plain/alias outcomes. LibriSpeech WER is167/5560=3.004%; AMI276/3400=8.118%, strict TermAcc0/201 versus case-insensitive lexical198/201. Replay timing is separate from historical producer inference. Public Whisper stopped after32 LibriSpeech acoustics rows at a normal batch boundary for GPU coordination and RAM release; no full public Whisper score is claimed. ContextASR120 is BANK-family oracle-entity TTS. Hear320 represents40 waveforms/20 parents: C0/C1/U/C3 each has46.25% branch recall, paired parent-cluster95% CI40–50%, with zero condition or alias gain.
