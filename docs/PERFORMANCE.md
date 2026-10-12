# App performance release protocol

Owner: performance-release. Outputs: `D:/runs/performance-release/`. Spend cap: $0.
GPU follow-up owner: performance-gpu; all new artifacts use
`D:/contextvoice-data/runs/performance-gpu/`. The earlier D:/runs paths below
are inherited CPU evidence. The lead's explicit task authorization superseded
the absent file gate; it was recorded before CUDA launch.
No microphone, clipboard, paid/local LLM, or model downloads are used. GPU work
requires `D:/runs/performance-release/gpu-authorized.json`, then holds the shared
`util.gpu_lock` for a bounded batch and releases all models on the owning thread.

## Frozen DEV selection

Use the production-context coding manifest. Select twelve complete 4.5–5.5 second
DEV WAVs using sorted-speaker round robin; within each voice use distance from
five seconds then ID. References, target counts and previous ASR quality never
affect selection. Store manifest/audio SHA256 and refuse overwriting the freeze.
These are synthetic Kokoro voices, not human recordings or held-out evidence.
Do not crop speech or relabel public test corpora as DEV. All configurations use
the same freeze. Freeze winning settings separately before any held-out test.

## Measurement contract

Measure real Pipeline, app CLI and loopback HTTP routes. Distinguish process
startup, HTTP health (route readiness only), first model inference, and subsequent
requests. Do not call `/health` model readiness. End-to-end wall includes WAV
decode, context, inference, fusion and output serialization; per-stage Pipeline
timings omit transport and file decoding. Report p50/p95, request count, unique
clips, voices and fraction under 1500ms for complete five-second clips. Small-N
p95 is descriptive; never infer a population tail guarantee from a smoke run.

Context modes: **fresh** explicitly forces collection each request; **cached**
precollects the same repo immediately before each request and records that cost
separately, requiring a reported cache hit; **provided** precollects a real bundle
and injects it into Pipeline, reporting precollection separately. Provided is
not available through the HTTP/CLI public contract. OS file caches remain warm;
fresh means fresh collector work, not a cold disk. Cache hits cannot be reported
as fresh. Corpus contexts/reference snippets never enter production collection.

Report strict boundary-aware TermAcc, inserted context terms per utterance and
micro WER from `contextvoice.eval.metrics` alongside latency, using exactly the
same outputs. A fast run with failed identifier recovery is not joint success.
No quality acceptance threshold was assigned: report numbers without inventing
one. Tiny CPU is a harness smoke, not a candidate for the release claim.

Compare app-default GPU release-after-clip behavior separately from an explicit
retained ASR session on the same model worker thread. Never enter a session on
the caller thread then submit inference to another thread. A retained-session
result does not establish default serving latency. Optional DEV candidates:
Whisper beam 1/5 × float16/int8_float16, fixed 16 hints; Parakeet no hints (backend
ignores context). No phoneme replay cache is called fresh acoustic computation.

Memory: sample current-process RSS and device-wide `nvidia-smi` memory during GPU
runs; label device-wide usage, baseline and post-release explicitly. Torch peak
allocator counters alone miss CTranslate2/ORT. Record Windows process peak RSS
separately (includes import/startup). Sampling can miss short allocation spikes.
Cancellation must drain active inference before shutdown, reject subsequent work,
and release owned engines/context on the model thread. Test those properties
offline with a blocking engine; report native cancellation as pending until run.

## Commands

From the assigned worktree in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/scripts"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = 'D:/runs/performance-release/tmp'
$env:TMP = $env:TEMP
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/performance_protocol.py
& $python -m pytest tests/performance -q -p no:cacheprovider --basetemp D:/runs/performance-release/pytest
& $python scripts/performance_bounded.py --timeout 180 -- --output D:/runs/performance-release/tiny-new.json --engine tiny --device cpu --transport http --smoke-count 6 --repeats 2 --max-seconds 150
& $python scripts/performance_cli.py --output D:/runs/performance-release/tiny-cli-new.json --count 2
& $python scripts/performance_lifecycle.py
```

The native lifecycle script refuses replacing its existing result. CLI is CPU
smoke only: CUDA CLI startup remains pending. HTTP uses an actual socket and
uvicorn; TestClient timings are not substituted for transport measurements.

Authorized CUDA examples (do not execute before the gate exists):

```powershell
& $python scripts/performance_bounded.py --timeout 300 -- --output D:/runs/performance-release/parakeet-session-dev.json --engine parakeet --device cuda --lifetime session --transport pipeline --context-modes fresh cached provided --repeats 2 --max-seconds 240
& $python scripts/performance_bounded.py --timeout 300 -- --output D:/runs/performance-release/parakeet-http-app.json --engine parakeet --device cuda --lifetime app --transport http --smoke-count 3 --repeats 1 --max-seconds 240
& $python scripts/performance_bounded.py --timeout 300 -- --output D:/runs/performance-release/whisper-b1-f16-dev.json --engine whisper --device cuda --lifetime session --beam 1 --compute-type float16 --repeats 2 --max-seconds 240
```

Whisper alternatives change only `--beam` (1/5) and `--compute-type`
(float16/int8_float16), with distinct output paths. The GPU lock lives on the
model worker throughout each bounded batch. Native calls can exceed the runner's
between-request deadline; use `performance_bounded.py` for a hard process bound.
Deadline termination returns 124; partial reports remain explicitly incomplete,
and clean native release is unverified after forced termination. Normal shutdown
explicitly closes injected engines because Pipeline treats them as caller-owned.

Cold CLI wall includes interpreter/import/model startup and teardown. HTTP
`health_ready_ms`, worker readiness and result-ready elapsed time begin at script
startup; they exclude interpreter initialization. Retained-session model load is
recorded separately from first inference. These are model-cold, filesystem-cache
unspecified measurements; no machine reboot or eviction is implied.

`context_preparation_ms` records forced real precollection before each cached or
provided request. Report both request latency and latency including preparation.
Stage p50/p95, micro quality and per-request output are in each JSON. Report
settings and package versions distinguish Tiny's fixed beam1/int8 from CUDA
settings. The external bound records total process wall separately when complete.
No large models/outputs or dependency changes belong in this checkout.

## Authorized GPU follow-up (2026-10-12)

`performance_gpu_batch.py --seconds 590 --fusion none` uses one frozen matrix
and a hard timeout on each actual inference child. It waits for the normal
shared-lock release; model workers hold `gpu_lock` during bounded cohorts.
Every request records whether the model remains loaded and its load/release
operations. GPU models released after every clip are always labelled cold loads,
even when the OS file cache and CUDA libraries are already warm. Fresh context
means real collector work on each request; cached context records immediate real
precollection separately. No transcript or acoustic replay is used.

This follow-up measured safe **hints OFF** and **fusion none**. That is the plain
Pipeline smoke and production per-clip ASR lifetime, not the complete conservative
auto-fusion release path. The configured 16-hint cap has effective count zero.
Whisper uses cached large-v3-turbo, beam5, float16; Parakeet uses its existing
CUDA ONNX model with backend-default CPU threading. No new models or deps.

The lead subsequently prioritized retained Pipeline and authorized an extra
**120 seconds only for resident diagnostics**, ending no later than 18:49:15
CEST. `performance_resident_extension.py` records that authorization, refuses
repeating it, bounds its whole sequence including lock waits to 120 seconds,
and keeps session entry/inference/release on the same app model worker.
It finished at **18:48:37**, after **109.0 seconds**. The final completion marker
contains `resident_extension_complete=true`; baseline work can then resume.

The existing baseline loop reacquired the lock between cohorts. The HTTP server
started, but its GPU worker timed out before any transcription. The original
launcher's final availability probe also timed out. The launcher now writes
its completion marker even if a different worker has acquired the shared lock;
it reports child exit and shared-lock availability separately. Parakeet HTTP was
skipped under the lead's revised priority. There is no CUDA HTTP latency claim.

Run the offline report only after the final marker:

```powershell
$env:PYTHONPATH = "$PWD/src;$PWD/scripts"
& D:/contextvoice-data/venv/Scripts/python.exe scripts/performance_report.py
```

It refuses replacing `summary.json`. The first Whisper per-clip run exposed a
mutable lifetime-log alias; its load/release detail is excluded. Wall times,
quality, context hashes and unloaded-state checks are unaffected. Subsequent
runs use snapshot copies, verified offline. No TEST data was opened, no winner
was declared, and no production residency option was benchmarked here.
