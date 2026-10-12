# Real ContextVoice baseline measurements

Updated UTC: 2026-10-12T15:24:53.048514+00:00

Paid calls: **0**; worker spend: **$0**. LLM decoding and resolver remain blocked.

| Run | Dataset / split / condition | Variant | n | Errors | Written WER | TermAcc | TermFA/utt | Spoken WER | Fresh E2E ms | Fresh n | RTF |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot-cpu-dev | synth-coding-pilot/dev | plain | 18 | 0 | 24.41% | 24.24% | 0.167 | 18.42% | 24444.798 | 18 | 4.445 |

Quality uses canonical evaluator micro-aggregated metrics. Written and spoken references differ.
Incomplete run rows are flushed partial measurements, not full dataset scores.
Fresh E2E covers only zero-cache rows. Cache-write overhead is included for readwrite runs; cache-off runs independently measure complete pipelines. Warm-session rows exclude startup/cleanup, which are separately recorded in each report's session_batches.
CPU: faster-whisper large-v3-turbo, int8, beam 5, two threads, local prefetched model. Hardware contention and first cold load affect latency. GPU runs record their own model/settings.
Pilot dev/test remain separate; no quality settings were tuned on test. Public test remains evaluation-only. Synthetic speech does not establish human coding-dictation performance.
Hear conditions are separate; branch recall and parent-paired deltas are in the JSON sidecar. Complete group/condition coverage is required before interpreting paired comparisons. Generic TermAcc applies primarily to C3; empty-target conditions have no TermAcc denominator.

Detailed evidence: `D:\contextvoice-data\runs\baselines-real`. Frozen selections and SHA256 are under `freeze-wave*/`. Per-row base_transcript retains acoustic hypotheses/timestamps/confidences for decoder round 2.
