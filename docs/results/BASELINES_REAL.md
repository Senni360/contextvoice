# Real ContextVoice baseline measurements

Updated UTC: 2026-10-12T16:43:41.319781+00:00

Paid calls: **0**; worker spend: **$0**. LLM decoding and resolver remain blocked.

| Run / status | Dataset / split / condition | Variant | n | Errors | Written WER | TermAcc | Attempted term recall | TermFA/utt | Spoken WER | Fresh E2E ms | Fresh n | RTF |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| controls-dev-first-gpu16/complete | coding-controls-project/dev | fusion | 16 | 0 | 12.39% | 100.00% | 100.00% | 0.938 | 12.39% | — | 0 | — |
| controls-dev-first-gpu16/complete | coding-controls-project/dev | plain | 16 | 0 | 0.88% | 100.00% | 100.00% | 0.000 | 0.88% | 434.194 | 16 | 0.169 |
| controls-dev-gpu56/complete | coding-controls-project/dev | aliases | 56 | 0 | 10.34% | 100.00% | 100.00% | 0.821 | 11.63% | — | 0 | — |
| controls-dev-gpu56/complete | coding-controls-project/dev | fusion | 56 | 0 | 10.34% | 100.00% | 100.00% | 0.821 | 11.63% | — | 0 | — |
| controls-dev-gpu56/complete | coding-controls-project/dev | plain | 56 | 0 | 2.84% | 30.00% | 30.00% | 0.000 | 1.55% | 461.117 | 56 | 0.196 |
| controls-dev-no-exact-phonetic/complete | coding-controls-project/dev | fusion | 56 | 0 | 2.84% | 30.00% | 30.00% | 0.000 | 1.55% | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/C0 | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/C1 | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/C3 | aliases | 80 | 0 | 8.46% | 54.55% | 54.55% | 0.000 | 53400.00% | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/U | aliases | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | — | 0 | — |
| hear-parakeet-cpu/complete | hearincontext-english/C0 | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 513.735 | 7 | 0.154 |
| hear-parakeet-cpu/complete | hearincontext-english/C1 | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 503.123 | 9 | 0.169 |
| hear-parakeet-cpu/complete | hearincontext-english/C3 | plain | 80 | 0 | 8.46% | 48.48% | 48.48% | 0.000 | 53400.00% | 432.941 | 7 | 0.157 |
| hear-parakeet-cpu/complete | hearincontext-english/U | plain | 80 | 0 | 8.46% | — | — | 0.000 | 53400.00% | 1176.647 | 17 | 0.373 |
| paired-dev-whisper-gpu-asr/running | synth-coding/dev | hints | 420 | 0 | 34.53% | 29.15% | 29.15% | 0.055 | 30.82% | 491.298 | 420 | 0.099 |
| paired-dev-whisper-gpu-asr/running | synth-coding/dev | plain | 420 | 0 | 40.17% | 16.46% | 16.46% | 0.060 | 23.83% | 501.423 | 420 | 0.101 |
| paired-dev-whisper-gpu-asr/running | synth-coding-production/dev | plain | 162 | 0 | 39.43% | 17.44% | 17.44% | 0.488 | 22.35% | — | 0 | — |
| pilot-cpu-dev/interrupted | synth-coding-pilot/dev | hints | 6 | 5 | 44.44% | 100.00% | 20.00% | 0.000 | 53.85% | 28407.461 | 1 | 4.484 |
| pilot-cpu-dev/interrupted | synth-coding-pilot/dev | plain | 21 | 0 | 24.19% | 23.08% | 23.08% | 0.143 | 17.80% | 25417.241 | 21 | 4.578 |
| pilot-cpu-dev-aliases/complete | synth-coding-pilot/dev | aliases | 21 | 0 | 12.10% | 69.23% | 69.23% | 0.286 | 28.80% | — | 0 | — |
| pilot-cpu-hints16-dev/complete | synth-coding-pilot/dev | hints | 21 | 0 | 14.92% | 53.85% | 53.85% | 0.048 | 26.21% | 21666.575 | 21 | 3.903 |
| pilot-cpu-hints16-smoke-test/complete | synth-coding-pilot/test | hints | 9 | 0 | 37.50% | 0.00% | 0.00% | 0.000 | 22.81% | 24072.721 | 9 | 4.843 |
| pilot-cpu-smoke-test/complete | synth-coding-pilot/test | aliases | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 34.21% | — | 0 | — |
| pilot-cpu-smoke-test/complete | synth-coding-pilot/test | plain | 9 | 0 | 37.50% | 0.00% | 0.00% | 0.000 | 21.05% | 23679.187 | 9 | 4.764 |
| pilot-cpu-uncached-fusion3-pinned/complete | synth-coding-pilot/dev | fusion | 3 | 0 | 18.92% | 75.00% | 75.00% | 0.333 | 14.29% | 18944.397 | 3 | 3.411 |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | aliases | 3 | 0 | 18.92% | 75.00% | 75.00% | 0.333 | 14.29% | 13487.847 | 3 | 2.429 |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | fusion | 3 | 3 | — | — | 0.00% | — | — | — | 0 | — |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | hints | 3 | 0 | 27.03% | 25.00% | 25.00% | 0.000 | 11.90% | 15039.114 | 3 | 2.708 |
| pilot-cpu-uncached-latency3/complete_with_errors | synth-coding-pilot/dev | plain | 3 | 0 | 29.73% | 0.00% | 0.00% | 0.333 | 7.14% | 15974.569 | 3 | 2.876 |
| pilot-parakeet-cpu-dev/complete | synth-coding-pilot/dev | aliases | 21 | 0 | 10.89% | 84.62% | 84.62% | 0.143 | 30.74% | — | 0 | — |
| pilot-parakeet-cpu-dev/complete | synth-coding-pilot/dev | plain | 21 | 0 | 24.60% | 28.21% | 28.21% | 0.000 | 17.48% | 13019.731 | 21 | 2.345 |
| pilot-parakeet-cpu-smoke-test/complete | synth-coding-pilot/test | aliases | 9 | 0 | 29.17% | 50.00% | 50.00% | 0.556 | 34.21% | — | 0 | — |
| pilot-parakeet-cpu-smoke-test/complete | synth-coding-pilot/test | plain | 9 | 0 | 39.58% | 0.00% | 0.00% | 0.000 | 21.93% | 1750.839 | 9 | 0.352 |
| pilot-parakeet-phones-replay-v2-dev/complete | synth-coding-pilot/dev | fusion | 21 | 0 | 10.89% | 84.62% | 84.62% | 0.143 | 30.74% | — | 0 | — |
| pilot-parakeet-phones-replay-v2-test/complete | synth-coding-pilot/test | fusion | 9 | 0 | 29.17% | 50.00% | 50.00% | 0.556 | 34.21% | — | 0 | — |
| pilot-trie-cpu-dev/complete | synth-coding-pilot/dev | decoder_trie | 21 | 0 | 23.39% | 33.33% | 33.33% | 0.000 | 19.74% | 1303.743 | 21 | 0.235 |
| pilot-trie-cpu-dev/complete | synth-coding-pilot/dev | decoder_trie_plain | 21 | 0 | 26.21% | 30.77% | 30.77% | 0.000 | 17.80% | 1535.312 | 21 | 0.277 |
| pilot-trie-cpu-smoke-test/complete | synth-coding-pilot/test | decoder_trie | 9 | 0 | 41.67% | 0.00% | 0.00% | 0.222 | 17.54% | 1296.960 | 9 | 0.261 |
| pilot-trie-cpu-smoke-test/complete | synth-coding-pilot/test | decoder_trie_plain | 9 | 0 | 42.71% | 0.00% | 0.00% | 0.111 | 18.42% | 1263.644 | 9 | 0.254 |
| pilot-whisper-hints-cumulative-dev/complete | synth-coding-pilot/dev | aliases+ASR hints | 21 | 0 | 9.68% | 76.92% | 76.92% | 0.190 | 31.72% | — | 0 | — |
| pilot-whisper-hints-cumulative-dev/complete | synth-coding-pilot/dev | fusion+ASR hints | 21 | 0 | 9.68% | 76.92% | 76.92% | 0.190 | 31.72% | — | 0 | — |
| pilot-whisper-hints-cumulative-test/complete | synth-coding-pilot/test | aliases+ASR hints | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 33.33% | — | 0 | — |
| pilot-whisper-hints-cumulative-test/complete | synth-coding-pilot/test | fusion+ASR hints | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 33.33% | — | 0 | — |
| pilot-whisper-phones-replay-v2-dev/complete | synth-coding-pilot/dev | fusion | 21 | 0 | 12.10% | 69.23% | 69.23% | 0.286 | 28.80% | — | 0 | — |
| pilot-whisper-phones-replay-v2-test/complete | synth-coding-pilot/test | fusion | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 34.21% | — | 0 | — |
| public12-parakeet-cpu/complete | ami-technical-test/test | aliases | 12 | 0 | 4.32% | 100.00% | 100.00% | 0.000 | 18400.00% | — | 0 | — |
| public12-parakeet-cpu/complete | ami-technical-test/test | plain | 12 | 0 | 4.32% | 0.00% | 0.00% | 0.000 | 18400.00% | 640.918 | 12 | 0.131 |
| public12-parakeet-cpu/complete | contextasr-english/test | aliases | 12 | 0 | 15.79% | 44.19% | 44.19% | 0.000 | 123800.00% | — | 0 | — |
| public12-parakeet-cpu/complete | contextasr-english/test | plain | 12 | 0 | 15.79% | 39.53% | 39.53% | 0.000 | 123800.00% | 5641.501 | 12 | 0.130 |
| public12-parakeet-cpu/complete | librispeech-test-clean/test | aliases | 12 | 0 | 1.81% | — | — | 0.000 | 38800.00% | — | 0 | — |
| public12-parakeet-cpu/complete | librispeech-test-clean/test | plain | 12 | 0 | 1.81% | — | — | 0.000 | 38800.00% | 2047.995 | 12 | 0.172 |

Quality uses canonical evaluator micro-aggregated metrics. Written and spoken references differ.
Incomplete run rows are flushed partial measurements, not full dataset scores.
Fresh E2E covers only zero-cache rows. Cache-write overhead is included for readwrite runs; cache-off runs independently measure complete pipelines. Warm-session rows exclude startup/cleanup, which are separately recorded in each report's session_batches.
CPU: faster-whisper large-v3-turbo, int8, beam 5, two threads, local prefetched model. Hardware contention and first cold load affect latency. GPU runs record their own model/settings.
Pilot split labels are preserved, but ALL pilot rows are development/smoke because requests overlap full synth. Full held-out results require frozen overlap-excluded selection and dev-fixed settings. Public test remains evaluation-only. Held-out requests exclude pilot overlaps; test repository contexts were seen in pilot smoke. Synthetic speech does not establish human coding-dictation performance.
ContextASR: all 120 clips are BANK-family publisher TTS with oracle entity lists. AMI: preserved uppercase references/terms impose a case penalty in strict TermAcc. Benchmark-specific paired/lexical companion metrics are separately owned by benchmark-pairs.
Hear conditions are separate; branch recall and parent-paired deltas are in the JSON sidecar. Complete group/condition coverage is required before interpreting paired comparisons. Generic TermAcc applies primarily to C3; empty-target conditions have no TermAcc denominator.

Detailed evidence: `D:\contextvoice-data\runs\baselines-real`. Frozen selections and SHA256 are under `freeze-wave*/`. Per-row base_transcript retains acoustic hypotheses/timestamps/confidences for decoder round 2.
