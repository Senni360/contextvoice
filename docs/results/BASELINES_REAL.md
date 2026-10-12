# Real ContextVoice baseline measurements

Final release evidence (2026-10-12): see [paired coding171 and latency](BASELINES_PAIRED_CODING.md). Both engines completed fixed-policy171 TEST in both context views; genuine recognized phones changed no alias hypotheses. LibriSpeech240+AMI160 headline evidence is the independent full cache audit, `D:/contextvoice-data/runs/public-human/full-cache-audit-v3/READY.json`, not the partial duplicate CPU run. Baseline native processes have exited after normal session cleanup; `native-drain-final.json` records the final32-row public Whisper stop. No full public Whisper claim, new inference, paid calls or dependencies.

The following original ledger is a historical snapshot at17:38:35Z. Its `running` statuses reflect that snapshot; current completed matrices are listed in the final supplement below. Early Hear spoken-WER fields (including53400%) are invalid diagnostics and are excluded from release conclusions; use preserved written references and the paired branch companion. Historical pre-guard aliases are not current-policy results.

Updated UTC: 2026-10-12T17:38:35.009818+00:00

Paid calls: **0**; worker spend: **$0**. LLM decoding and resolver remain blocked.

| Run / status | Dataset / split / condition | Variant | n | Errors | Written WER | TermAcc | Attempted term recall | TermFA/utt | Spoken WER | Absent ctx targets | Fresh E2E ms | Fresh n | RTF |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| coding-dev4-producer-compatibility/complete | synth-coding/dev | acoustics | 4 | 0 | 45.24% | 20.00% | 20.00% | 0.000 | 18.97% | 0 | 17534.907 | 4 | 3.246 |
| coding-dev420-parakeet-gpu-acoustics/running | synth-coding/dev | acoustics | 7 | 0 | 53.85% | 14.29% | 14.29% | 0.000 | 18.60% | 0 | — | 0 | — |
| coding-dev64-gpu-acoustics/complete | synth-coding/dev | acoustics | 64 | 0 | 41.74% | 20.00% | 20.00% | 0.078 | 24.41% | 0 | — | 0 | — |
| coding-heldout171-gpu-acoustics/complete | synth-coding/test | acoustics | 171 | 0 | 50.84% | 9.40% | 9.40% | 0.047 | 28.35% | 0 | 1858.652 | 171 | 0.390 |
| controls-dev-first-gpu16/complete | coding-controls-project/dev | fusion | 16 | 0 | 12.39% | 100.00% | 100.00% | 0.938 | 12.39% | 0 | — | 0 | — |
| controls-dev-first-gpu16/complete | coding-controls-project/dev | plain | 16 | 0 | 0.88% | 100.00% | 100.00% | 0.000 | 0.88% | 0 | 434.194 | 16 | 0.169 |
| controls-dev-gpu56/complete | coding-controls-project/dev | aliases | 56 | 0 | 10.34% | 100.00% | 100.00% | 0.821 | 11.63% | 0 | — | 0 | — |
| controls-dev-gpu56/complete | coding-controls-project/dev | fusion | 56 | 0 | 10.34% | 100.00% | 100.00% | 0.821 | 11.63% | 0 | — | 0 | — |
| controls-dev-gpu56/complete | coding-controls-project/dev | plain | 56 | 0 | 2.84% | 30.00% | 30.00% | 0.000 | 1.55% | 0 | 461.117 | 56 | 0.196 |
| controls-dev-no-exact-phonetic/complete | coding-controls-project/dev | fusion | 56 | 0 | 2.84% | 30.00% | 30.00% | 0.000 | 1.55% | 0 | — | 0 | — |
| controls-test-gpu69-acoustics/complete | coding-controls-project/test | acoustics | 69 | 0 | 2.99% | 60.00% | 60.00% | 0.000 | 4.14% | 0 | 3106.736 | 69 | 1.252 |
| hear-parakeet-cpu/complete | hearincontext-english/C0 | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/C1 | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/C3 | aliases | 80 | 0 | 8.46% | 54.55% | 54.55% | 0.000 | 53400.00% | 0 | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/U | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/C0 | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | 513.735 | 7 | 0.154 |
| hear-parakeet-cpu/complete | hearincontext-english/C1 | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | 503.123 | 9 | 0.169 |
| hear-parakeet-cpu/complete | hearincontext-english/C3 | plain | 80 | 0 | 8.46% | 48.48% | 48.48% | 0.000 | 53400.00% | 0 | 432.941 | 7 | 0.157 |
| hear-parakeet-cpu/complete | hearincontext-english/U | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | 1176.647 | 17 | 0.373 |
| paired-dev-whisper-gpu-asr/interrupted | synth-coding/dev | hints | 420 | 0 | 34.53% | 29.15% | 29.15% | 0.055 | 30.82% | 0 | 491.298 | 420 | 0.099 |
| paired-dev-whisper-gpu-asr/interrupted | synth-coding/dev | plain | 420 | 0 | 40.17% | 16.46% | 16.46% | 0.060 | 23.83% | 0 | 501.423 | 420 | 0.101 |
| paired-dev-whisper-gpu-asr/interrupted | synth-coding-production/dev | hints | 128 | 0 | 32.84% | 22.07% | 22.07% | 0.438 | 28.90% | 102 | 457.205 | 128 | 0.097 |
| paired-dev-whisper-gpu-asr/interrupted | synth-coding-production/dev | plain | 420 | 0 | 40.17% | 16.46% | 16.46% | 0.517 | 23.83% | 329 | — | 0 | — |
| paired-dev-whisper-guarded-aliases/complete | synth-coding/dev | aliases | 420 | 0 | 28.34% | 59.24% | 59.24% | 0.088 | 37.38% | 0 | — | 0 | — |
| paired-dev-whisper-guarded-aliases/complete | synth-coding-production/dev | aliases | 420 | 0 | 37.78% | 23.48% | 23.48% | 0.571 | 27.05% | 329 | — | 0 | — |
| paired-heldout171-whisper-cumulative/complete | synth-coding/test | aliases+ASR hints | 171 | 0 | 32.94% | 51.71% | 51.71% | 0.064 | 41.01% | 0 | — | 0 | — |
| paired-heldout171-whisper-cumulative/complete | synth-coding/test | fusion+ASR hints | 171 | 0 | 32.94% | 51.71% | 51.71% | 0.064 | 41.01% | 0 | — | 0 | — |
| paired-heldout171-whisper-cumulative/complete | synth-coding-production/test | aliases+ASR hints | 171 | 0 | 43.29% | 20.51% | 20.51% | 0.608 | 32.32% | 94 | — | 0 | — |
| paired-heldout171-whisper-cumulative/complete | synth-coding-production/test | fusion+ASR hints | 171 | 0 | 43.29% | 20.51% | 20.51% | 0.608 | 32.32% | 94 | — | 0 | — |
| paired-heldout171-whisper-hints/complete | synth-coding/test | hints | 171 | 0 | 42.42% | 13.68% | 13.68% | 0.006 | 30.69% | 0 | 460.285 | 171 | 0.097 |
| paired-heldout171-whisper-hints/complete | synth-coding-production/test | hints | 171 | 0 | 45.48% | 10.68% | 10.68% | 0.591 | 29.69% | 94 | 470.791 | 171 | 0.099 |
| paired-heldout171-whisper-quality/complete | synth-coding/test | aliases | 171 | 0 | 39.68% | 55.13% | 55.13% | 0.105 | 40.67% | 0 | — | 0 | — |
| paired-heldout171-whisper-quality/complete | synth-coding/test | fusion | 171 | 0 | 39.68% | 55.13% | 55.13% | 0.105 | 40.67% | 0 | — | 0 | — |
| paired-heldout171-whisper-quality/complete | synth-coding/test | plain | 171 | 0 | 50.84% | 9.40% | 9.40% | 0.047 | 28.35% | 0 | — | 0 | — |
| paired-heldout171-whisper-quality/complete | synth-coding-production/test | aliases | 171 | 0 | 47.72% | 22.22% | 22.22% | 0.497 | 32.03% | 94 | — | 0 | — |
| paired-heldout171-whisper-quality/complete | synth-coding-production/test | fusion | 171 | 0 | 47.72% | 22.22% | 22.22% | 0.497 | 32.03% | 94 | — | 0 | — |
| paired-heldout171-whisper-quality/complete | synth-coding-production/test | plain | 171 | 0 | 50.84% | 9.40% | 9.40% | 0.474 | 28.35% | 94 | — | 0 | — |
| pilot-cpu-dev/interrupted | synth-coding-pilot/dev | hints | 6 | 5 | 44.44% | 100.00% | 20.00% | 0.000 | 53.85% | 0 | 28407.461 | 1 | 4.484 |
| pilot-cpu-dev/interrupted | synth-coding-pilot/dev | plain | 21 | 0 | 24.19% | 23.08% | 23.08% | 0.143 | 17.80% | 0 | 25417.241 | 21 | 4.578 |
| pilot-cpu-dev-aliases/complete | synth-coding-pilot/dev | aliases | 21 | 0 | 12.10% | 69.23% | 69.23% | 0.286 | 28.80% | 0 | — | 0 | — |
| pilot-cpu-hints16-dev/complete | synth-coding-pilot/dev | hints | 21 | 0 | 14.92% | 53.85% | 53.85% | 0.048 | 26.21% | 0 | 21666.575 | 21 | 3.903 |
| pilot-cpu-hints16-smoke-test/complete | synth-coding-pilot/test | hints | 9 | 0 | 37.50% | 0.00% | 0.00% | 0.000 | 22.81% | 0 | 24072.721 | 9 | 4.843 |
| pilot-cpu-smoke-test/complete | synth-coding-pilot/test | aliases | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 34.21% | 0 | — | 0 | — |
| pilot-cpu-smoke-test/complete | synth-coding-pilot/test | plain | 9 | 0 | 37.50% | 0.00% | 0.00% | 0.000 | 21.05% | 0 | 23679.187 | 9 | 4.764 |
| pilot-cpu-uncached-fusion3-pinned/complete | synth-coding-pilot/dev | fusion | 3 | 0 | 18.92% | 75.00% | 75.00% | 0.333 | 14.29% | 0 | 18944.397 | 3 | 3.411 |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | aliases | 3 | 0 | 18.92% | 75.00% | 75.00% | 0.333 | 14.29% | 0 | 13487.847 | 3 | 2.429 |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | fusion | 3 | 3 | — | — | 0.00% | — | — | 0 | — | 0 | — |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | hints | 3 | 0 | 27.03% | 25.00% | 25.00% | 0.000 | 11.90% | 0 | 15039.114 | 3 | 2.708 |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | plain | 3 | 0 | 29.73% | 0.00% | 0.00% | 0.333 | 7.14% | 0 | 15974.569 | 3 | 2.876 |
| pilot-parakeet-cpu-dev/complete | synth-coding-pilot/dev | aliases | 21 | 0 | 10.89% | 84.62% | 84.62% | 0.143 | 30.74% | 0 | — | 0 | — |
| pilot-parakeet-cpu-dev/complete | synth-coding-pilot/dev | plain | 21 | 0 | 24.60% | 28.21% | 28.21% | 0.000 | 17.48% | 0 | 13019.731 | 21 | 2.345 |
| pilot-parakeet-cpu-smoke-test/complete | synth-coding-pilot/test | aliases | 9 | 0 | 29.17% | 50.00% | 50.00% | 0.556 | 34.21% | 0 | — | 0 | — |
| pilot-parakeet-cpu-smoke-test/complete | synth-coding-pilot/test | plain | 9 | 0 | 39.58% | 0.00% | 0.00% | 0.000 | 21.93% | 0 | 1750.839 | 9 | 0.352 |
| pilot-parakeet-phones-replay-v2-dev/complete | synth-coding-pilot/dev | fusion | 21 | 0 | 10.89% | 84.62% | 84.62% | 0.143 | 30.74% | 0 | — | 0 | — |
| pilot-parakeet-phones-replay-v2-test/complete | synth-coding-pilot/test | fusion | 9 | 0 | 29.17% | 50.00% | 50.00% | 0.556 | 34.21% | 0 | — | 0 | — |
| pilot-trie-cpu-dev/complete | synth-coding-pilot/dev | decoder_trie | 21 | 0 | 23.39% | 33.33% | 33.33% | 0.000 | 19.74% | 0 | 1303.743 | 21 | 0.235 |
| pilot-trie-cpu-dev/complete | synth-coding-pilot/dev | decoder_trie_plain | 21 | 0 | 26.21% | 30.77% | 30.77% | 0.000 | 17.80% | 0 | 1535.312 | 21 | 0.277 |
| pilot-trie-cpu-smoke-test/complete | synth-coding-pilot/test | decoder_trie | 9 | 0 | 41.67% | 0.00% | 0.00% | 0.222 | 17.54% | 0 | 1296.960 | 9 | 0.261 |
| pilot-trie-cpu-smoke-test/complete | synth-coding-pilot/test | decoder_trie_plain | 9 | 0 | 42.71% | 0.00% | 0.00% | 0.111 | 18.42% | 0 | 1263.644 | 9 | 0.254 |
| pilot-whisper-hints-cumulative-dev/complete | synth-coding-pilot/dev | aliases+ASR hints | 21 | 0 | 9.68% | 76.92% | 76.92% | 0.190 | 31.72% | 0 | — | 0 | — |
| pilot-whisper-hints-cumulative-dev/complete | synth-coding-pilot/dev | fusion+ASR hints | 21 | 0 | 9.68% | 76.92% | 76.92% | 0.190 | 31.72% | 0 | — | 0 | — |
| pilot-whisper-hints-cumulative-test/complete | synth-coding-pilot/test | aliases+ASR hints | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 33.33% | 0 | — | 0 | — |
| pilot-whisper-hints-cumulative-test/complete | synth-coding-pilot/test | fusion+ASR hints | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 33.33% | 0 | — | 0 | — |
| pilot-whisper-phones-replay-v2-dev/complete | synth-coding-pilot/dev | fusion | 21 | 0 | 12.10% | 69.23% | 69.23% | 0.286 | 28.80% | 0 | — | 0 | — |
| pilot-whisper-phones-replay-v2-test/complete | synth-coding-pilot/test | fusion | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 34.21% | 0 | — | 0 | — |
| production-dev-whisper-hints-completion/complete | synth-coding-production/dev | hints | 292 | 0 | 36.26% | 23.12% | 23.12% | 0.452 | 30.38% | 227 | 483.628 | 292 | 0.096 |
| public-full-parakeet-cpu-guarded/complete | ami-technical-test/test | aliases | 160 | 0 | 8.12% | 0.00% | 0.00% | 0.000 | 339500.00% | 0 | — | 0 | — |
| public-full-parakeet-cpu-guarded/complete | ami-technical-test/test | plain | 160 | 0 | 8.12% | 0.00% | 0.00% | 0.000 | 339500.00% | 0 | 837.011 | 160 | 0.124 |
| public-full-parakeet-cpu-guarded/complete | contextasr-english/test | aliases | 120 | 0 | 15.62% | 37.84% | 37.84% | 0.000 | 1205600.00% | 0 | — | 0 | — |
| public-full-parakeet-cpu-guarded/complete | contextasr-english/test | plain | 120 | 0 | 15.62% | 37.84% | 37.84% | 0.000 | 1205600.00% | 0 | 5274.283 | 120 | 0.123 |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/C0 | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | — | 0 | — |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/C1 | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | — | 0 | — |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/C3 | aliases | 80 | 0 | 8.46% | 48.48% | 48.48% | 0.000 | 53400.00% | 0 | — | 0 | — |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/U | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | — | 0 | — |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/C0 | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | 587.183 | 7 | 0.176 |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/C1 | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | 579.095 | 9 | 0.194 |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/C3 | plain | 80 | 0 | 8.46% | 48.48% | 48.48% | 0.000 | 53400.00% | 0 | 451.441 | 7 | 0.163 |
| public-full-parakeet-cpu-guarded/complete | hearincontext-english/U | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 0 | 529.951 | 17 | 0.168 |
| public-full-parakeet-cpu-guarded/complete | librispeech-test-clean/test | aliases | 240 | 0 | 3.00% | — | — | 0.000 | 552800.00% | 0 | — | 0 | — |
| public-full-parakeet-cpu-guarded/complete | librispeech-test-clean/test | plain | 240 | 0 | 3.00% | — | — | 0.000 | 552800.00% | 0 | 1350.353 | 240 | 0.151 |
| public12-parakeet-cpu/complete | ami-technical-test/test | aliases | 12 | 0 | 4.32% | 100.00% | 100.00% | 0.000 | 18400.00% | 0 | — | 0 | — |
| public12-parakeet-cpu/complete | ami-technical-test/test | plain | 12 | 0 | 4.32% | 0.00% | 0.00% | 0.000 | 18400.00% | 0 | 640.918 | 12 | 0.131 |
| public12-parakeet-cpu/complete | contextasr-english/test | aliases | 12 | 0 | 15.79% | 44.19% | 44.19% | 0.000 | 123800.00% | 0 | — | 0 | — |
| public12-parakeet-cpu/complete | contextasr-english/test | plain | 12 | 0 | 15.79% | 39.53% | 39.53% | 0.000 | 123800.00% | 0 | 5641.501 | 12 | 0.130 |
| public12-parakeet-cpu/complete | librispeech-test-clean/test | aliases | 12 | 0 | 1.81% | — | — | 0.000 | 38800.00% | 0 | — | 0 | — |
| public12-parakeet-cpu/complete | librispeech-test-clean/test | plain | 12 | 0 | 1.81% | — | — | 0.000 | 38800.00% | 0 | 2047.995 | 12 | 0.172 |

Quality uses canonical evaluator micro-aggregated metrics. Written and spoken references differ.
Incomplete run rows are flushed partial measurements, not full dataset scores.
Historical pilot and early controls aliases/fusion used pre-guard source revisions; they are diagnostic measurements, not scores for the later conservative release policy. The JSON evidence retains each run's configuration and component source hashes. Acoustics rows retain plain ASR output while measuring independent phone production; they do not apply fusion.
Paired coding context study: production_context_ablation keeps missing-context targets in all denominators. Full600 stand-in coverage is985/985 versus production558/985; top64 is757 versus184, while the actual fixed hint cap16 covers213 versus46 before tokenizer limits. The original stand-in context is target-selected; coverage is not an oracle-free accuracy claim.
Fresh E2E covers only zero-cache rows. Cache-write overhead is included for readwrite runs; cache-off runs independently measure complete pipelines. Warm-session rows exclude startup/cleanup, which are separately recorded in each report's session_batches.
CPU: faster-whisper large-v3-turbo, int8, beam 5, two threads, local prefetched model. Hardware contention and first cold load affect latency. GPU runs record their own model/settings.
Pilot split labels are preserved, but ALL pilot rows are development/smoke because requests overlap full synth. Full held-out results require frozen overlap-excluded selection and dev-fixed settings. Public test remains evaluation-only. Held-out requests exclude pilot overlaps; test repository contexts were seen in pilot smoke. Synthetic speech does not establish human coding-dictation performance.
ContextASR: all 120 clips are BANK-family publisher TTS with oracle entity lists. AMI: preserved uppercase references/terms impose a case penalty in strict TermAcc. Benchmark-specific paired/lexical companion metrics are separately owned by benchmark-pairs.
Hear conditions are separate; branch recall and parent-paired deltas are in the JSON sidecar. Complete group/condition coverage is required before interpreting paired comparisons. Generic TermAcc applies primarily to C3; empty-target conditions have no TermAcc denominator.

Detailed evidence: `D:\contextvoice-data\runs\baselines-real`. Frozen selections and SHA256 are under `freeze-wave*/`. Per-row base_transcript retains acoustic hypotheses/timestamps/confidences for decoder round 2.

## Final completed matrices

| Run | Dataset | Variant | n | Errors | WER | TermAcc | Fresh complete-pipeline mean ms | Fresh n |
|---|---|---|---:|---:|---:|---:|---:|---:|
| paired-dev420-whisper-quality | synth-coding | plain | 420 | 0 | 40,17% | 16,46% | — | 0 |
| paired-dev420-whisper-quality | synth-coding | aliases | 420 | 0 | 28,34% | 59,24% | — | 0 |
| paired-dev420-whisper-quality | synth-coding | fusion | 420 | 0 | 28,34% | 59,24% | — | 0 |
| paired-dev420-whisper-quality | synth-coding-production | plain | 420 | 0 | 40,17% | 16,46% | — | 0 |
| paired-dev420-whisper-quality | synth-coding-production | aliases | 420 | 0 | 37,78% | 23,48% | — | 0 |
| paired-dev420-whisper-quality | synth-coding-production | fusion | 420 | 0 | 37,78% | 23,48% | — | 0 |
| paired-dev420-whisper-cumulative | synth-coding | aliases+ASR hints | 420 | 0 | 26,95% | 57,09% | — | 0 |
| paired-dev420-whisper-cumulative | synth-coding | fusion+ASR hints | 420 | 0 | 26,95% | 57,09% | — | 0 |
| paired-dev420-whisper-cumulative | synth-coding-production | aliases+ASR hints | 420 | 0 | 33,81% | 26,86% | — | 0 |
| paired-dev420-whisper-cumulative | synth-coding-production | fusion+ASR hints | 420 | 0 | 33,81% | 26,86% | — | 0 |
| paired-dev420-parakeet-quality | synth-coding | plain | 420 | 0 | 44,62% | 16,87% | — | 0 |
| paired-dev420-parakeet-quality | synth-coding | aliases | 420 | 0 | 30,38% | 65,99% | — | 0 |
| paired-dev420-parakeet-quality | synth-coding | fusion | 420 | 0 | 30,38% | 65,99% | — | 0 |
| paired-dev420-parakeet-quality | synth-coding-production | plain | 420 | 0 | 44,62% | 16,87% | — | 0 |
| paired-dev420-parakeet-quality | synth-coding-production | aliases | 420 | 0 | 41,74% | 24,43% | — | 0 |
| paired-dev420-parakeet-quality | synth-coding-production | fusion | 420 | 0 | 41,74% | 24,43% | — | 0 |
| paired-heldout171-parakeet-quality | synth-coding | plain | 171 | 0 | 52,34% | 5,98% | — | 0 |
| paired-heldout171-parakeet-quality | synth-coding | aliases | 171 | 0 | 38,99% | 58,12% | — | 0 |
| paired-heldout171-parakeet-quality | synth-coding | fusion | 171 | 0 | 38,99% | 58,12% | — | 0 |
| paired-heldout171-parakeet-quality | synth-coding-production | plain | 171 | 0 | 52,34% | 5,98% | — | 0 |
| paired-heldout171-parakeet-quality | synth-coding-production | aliases | 171 | 0 | 48,53% | 20,51% | — | 0 |
| paired-heldout171-parakeet-quality | synth-coding-production | fusion | 171 | 0 | 48,53% | 20,51% | — | 0 |
| coding-dev420-parakeet-gpu-acoustics | synth-coding | acoustics | 420 | 0 | 44,62% | 16,87% | 1145,546 | 356 |
| coding-heldout171-parakeet-gpu-acoustics | synth-coding | acoustics | 171 | 0 | 52,34% | 5,98% | — | 0 |
| coding-dev3-whisper-gpu-uncached | synth-coding | plain | 3 | 0 | 40,00% | 25,00% | 2755,103 | 3 |
| coding-dev3-whisper-gpu-uncached | synth-coding | hints | 3 | 0 | 34,29% | 37,50% | 2412,556 | 3 |
| coding-dev3-whisper-gpu-uncached | synth-coding | aliases | 3 | 0 | 14,29% | 87,50% | 2940,101 | 3 |
| coding-dev3-whisper-gpu-uncached | synth-coding | fusion | 3 | 0 | 14,29% | 87,50% | 6343,056 | 3 |
| paired-overlap9-whisper-smoke-acoustics | synth-coding | acoustics | 9 | 0 | 36,46% | 0,00% | 7751,835 | 9 |
| paired-overlap9-whisper-smoke-acoustics | synth-coding | hints | 9 | 0 | 34,38% | 0,00% | 422,599 | 9 |
| paired-overlap9-whisper-smoke-acoustics | synth-coding-production | acoustics | 9 | 0 | 36,46% | 0,00% | — | 0 |
| paired-overlap9-whisper-smoke-acoustics | synth-coding-production | hints | 9 | 0 | 34,38% | 0,00% | 408,300 | 9 |
| paired-overlap9-whisper-quality | synth-coding | plain | 9 | 0 | 36,46% | 0,00% | — | 0 |
| paired-overlap9-whisper-quality | synth-coding | aliases | 9 | 0 | 26,04% | 40,00% | — | 0 |
| paired-overlap9-whisper-quality | synth-coding | fusion | 9 | 0 | 26,04% | 40,00% | — | 0 |
| paired-overlap9-whisper-quality | synth-coding-production | plain | 9 | 0 | 36,46% | 0,00% | — | 0 |
| paired-overlap9-whisper-quality | synth-coding-production | aliases | 9 | 0 | 36,46% | 0,00% | — | 0 |
| paired-overlap9-whisper-quality | synth-coding-production | fusion | 9 | 0 | 36,46% | 0,00% | — | 0 |
| production-dev-whisper-hints-completion | synth-coding-production | hints | 292 | 0 | 36,26% | 23,12% | 483,628 | 292 |

Warm-session acoustics exclude separately recorded startup/cleanup and may reuse one stage. Only cache-off DEV3 measures the complete GPU pipeline. Zero fresh rows means acoustic replay, never fresh latency. Production DEV hints completion292 joins the earlier128 disjoint IDs to420 in production-dev-hints-combined-summary.json. The nine pilot-overlap rows are smoke, even though their preserved manifest split label says test. Controls69 TEST remains an exposure-disclosed diagnostic. All171 TEST quality variants and above completions have zero utterance errors.
