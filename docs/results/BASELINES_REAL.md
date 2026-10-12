# Real ContextVoice baseline measurements

Updated UTC: 2026-10-12T15:43:22.433804+00:00

Paid calls: **0**; worker spend: **$0**. LLM decoding and resolver remain blocked.

| Run / status | Dataset / split / condition | Variant | n | Errors | Written WER | TermAcc | Attempted term recall | TermFA/utt | Spoken WER | Fresh E2E ms | Fresh n | RTF |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot-cpu-dev/interrupted | synth-coding-pilot/dev | hints | 6 | 5 | 44.44% | 100.00% | 20.00% | 0.000 | 53.85% | 28407.461 | 1 | 4.484 |
| pilot-cpu-dev/interrupted | synth-coding-pilot/dev | plain | 21 | 0 | 24.19% | 23.08% | 23.08% | 0.143 | 17.80% | 25417.241 | 21 | 4.578 |
| pilot-cpu-dev-aliases/complete | synth-coding-pilot/dev | aliases | 21 | 0 | 12.10% | 69.23% | 69.23% | 0.286 | 28.80% | — | 0 | — |
| pilot-cpu-hints16-dev/complete | synth-coding-pilot/dev | hints | 21 | 0 | 14.92% | 53.85% | 53.85% | 0.048 | 26.21% | 21666.575 | 21 | 3.903 |
| pilot-cpu-hints16-smoke-test/running | synth-coding-pilot/test | hints | 6 | 0 | 25.40% | 0.00% | 0.00% | 0.000 | 23.61% | 26772.136 | 6 | 5.586 |
| pilot-cpu-smoke-test/complete | synth-coding-pilot/test | aliases | 9 | 0 | 27.08% | 50.00% | 50.00% | 0.444 | 34.21% | — | 0 | — |
| pilot-cpu-smoke-test/complete | synth-coding-pilot/test | plain | 9 | 0 | 37.50% | 0.00% | 0.00% | 0.000 | 21.05% | 23679.187 | 9 | 4.764 |

Quality uses canonical evaluator micro-aggregated metrics. Written and spoken references differ.
Incomplete run rows are flushed partial measurements, not full dataset scores.
Fresh E2E covers only zero-cache rows. Cache-write overhead is included for readwrite runs; cache-off runs independently measure complete pipelines. Warm-session rows exclude startup/cleanup, which are separately recorded in each report's session_batches.
CPU: faster-whisper large-v3-turbo, int8, beam 5, two threads, local prefetched model. Hardware contention and first cold load affect latency. GPU runs record their own model/settings.
Pilot split labels are preserved, but ALL pilot rows are development/smoke because requests overlap full synth. Full held-out results require frozen overlap-excluded selection and dev-fixed settings. Public test remains evaluation-only. Synthetic speech does not establish human coding-dictation performance.
ContextASR: all 120 clips are BANK-family publisher TTS with oracle entity lists. AMI: preserved uppercase references/terms impose a case penalty in strict TermAcc. Benchmark-specific paired/lexical companion metrics are separately owned by benchmark-pairs.
Hear conditions are separate; branch recall and parent-paired deltas are in the JSON sidecar. Complete group/condition coverage is required before interpreting paired comparisons. Generic TermAcc applies primarily to C3; empty-target conditions have no TermAcc denominator.

Detailed evidence: `D:\contextvoice-data\runs\baselines-real`. Frozen selections and SHA256 are under `freeze-wave*/`. Per-row base_transcript retains acoustic hypotheses/timestamps/confidences for decoder round 2.
