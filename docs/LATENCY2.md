# Sprint 2 eager startup and live context

`Pipeline.warmup()` now prepares context and runs a discarded ASR probe before
recording. Run it through `PipelineWorker` so construction, session ownership,
inference and shutdown stay on one thread:

```python
options = PipelineOptions(keep_model_loaded=True)
worker = PipelineWorker(create_pipeline(options))
try:
    ready = worker.warmup(repo=project)
    result = worker.call("transcribe_file", wav_path, repo=project)
finally:
    worker.close()
```

For the app worker's service lifespan, use `await worker.awarmup(...)` before
accepting recordings, or expose a loading state while that call runs. This branch
does not edit `server.py`, `cli.py` or `desktop.py`; their owner must add the startup
hook. The early handoff is at
`D:\contextvoice-data\runs\s2-latency\interface.md`.

The result contains `timings_ms.context/asr/total`, `context_status`, `terms`,
`retained`, `probe` and `warnings`. Default one-second silence loads the model and
primes audio/VAD processing; it may not execute speech inference kernels. Supply
representative `audio` and `sample_rate` to prime those too. Probe text is discarded,
ASR hints are omitted, and no phonetic, fusion, decoder, resolver or LLM stage runs.
Direct pipeline calls and workers without `keep_model_loaded` do not claim residency.

Warm CUDA sessions retain the existing `gpu_lock` until shutdown, a failed job,
drained request cancellation or `worker.release_model()`. The next recording after
release reloads normally. This deliberately reserves the shared GPU; benchmark
sessions should be short. An unused pipeline now closes without acquiring the GPU
lock because it owns no native model resources.

## Context and ranking integration

`prepare_context`, `warmup` and `transcribe` accept:

- `context_revision`: a hashable live-thread/version token. Changes invalidate
  immediately, without a DB read or scan inside the cache.
- `context_files`: explicit recent/changed file dependencies. Their stats invalidate
  nested unstaged edits immediately. Other nested edits retain the existing hard TTL.
- `context_query` and `context_top_k=64`: input for an optional
  `Pipeline(..., context_ranker=rank_context)` callable.

Query-only changes reuse collected context. Ranking results have their own bounded
cache, keyed by collected-bundle version, query and top-k; file/revision changes and
explicit refresh invalidate the corresponding ranked data. Recent file paths are
forwarded to rankers that accept `recent_files`. Ranking remains opt-in and its
service owns its model/cache lifecycle. No T3 or ranking files were edited.

Parsed list/dict chat exports can now be cached; changes to their contents produce
a different digest. An injected collector may implement
`incremental(previous, repo, markdown, chat, context_revision, context_files)`;
only parameters its signature accepts are supplied. It receives an isolated copy
when an existing entry expires/changes. The collector owns delta correctness.
Forced refresh always uses full collection. Failed updates evict stale data.
The builtin collector continues to rebuild on source changes; this branch does not
change its scoring or approximate a merge of independently scored vocabularies.

## Cloud wiring

Builtin choices `gemini-audio` and `openai-transcribe` lazily resolve the cloud
worker's `contextvoice.asr.cloud` engines. Both require `allow_cloud=True`, including
injected engines with `is_cloud=True`. Gemini receives `options.model` only for
`google/gemini-*`; otherwise its module default applies. OpenAI uses its constructor
default `gpt-transcribe`. Cloud-only ASR bypasses the GPU lock; local phonetic/LLM
stages retain it. Cloud warm mode and cloud warmup are rejected before an audio call.
The cloud module must be integrated separately. No cloud calls were made here.

## Opt-in decision stage

`PipelineOptions(decision="none", decision_model=None)` preserves the default path.
Available explicit modes are `heard-first`, `trained`, `llm` and `jev`. The decider
is constructed once on first use and applied after fusion/decoder. A resolver is
rejected with any decision mode, including an injected resolver, so it cannot
override abstention. Request JSON adds `decisions`, a per-span list serialized
from the decision dataclasses (action, choice, suggested, p, calibration_id,
backend, reason and candidate/raw-score metadata). Timings include `decision`.

`trained` requires an explicit `decision_model` path under the data root and loads
it once. The app explicitly retains the factory's **0.98 substitution threshold**;
this is stricter than a training artifact's 0.82 threshold and must be reported as
a separate policy when evaluating. `llm` requires `allow_cloud=True` and an explicit
cloud `options.model`; the current decision package does not support Ollama.
`jev` uses its existing stub through `Decider`. Neither mode is enabled by default.
Warmup does not construct or execute a decider.

## Measurement and checks

From this worktree in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/app_latency_s2.py --requests 8 --max-seconds 180 --output D:\contextvoice-data\runs\s2-latency\whisper-dev8.json
& D:\contextvoice-data\venv\Scripts\python.exe scripts/app_latency_s2.py --http --precollect --audio D:\contextvoice-data\datasets\s2-tech-human-100\audio\mit-python-l1-0134110.wav --requests 8 --max-seconds 90 --output D:\contextvoice-data\runs\s2-latency\whisper-http-human8.json
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/app tests/app_review -q --basetemp D:\contextvoice-data\tmp\s2-latency-check
```

The benchmark uses separate cold/warm processes and fresh ASR. Default audio is
exposed synthetic DEV; `--audio` provides explicit clips. Direct-worker wall time
includes file decode, normalization, context preparation, ASR and fusion.
`--http` sends WAV bytes over a real loopback socket to the merged main server,
using this branch's pipeline/worker. It adds upload, HTTP validation, JSON serialization
and response time. `--precollect` prepares project context before startup and records
that cost separately; every request still measures context lookup/collection.
The final two HTTP requests force full collection. `--follow-t3` is optional and was
**not enabled** in the reserved-window measurements: the lead reported synchronous
T3 snapshot latency of 12–189 s and explicitly excluded a large copy while GPU-held.

GPU acquisition is nonblocking. The default `--mode both` parent bounds each child
by its request window plus 30 s, terminating only that benchmark's process tree on
a native stall. Normal shutdown drains the model worker and releases the owner-thread
GPU lease. Single-mode native calls have only a between-request time check.
`--debug-stacks` captures a small stack trace after 30 s for stalled native calls.
Already-downloaded models are required; Hugging Face network access is disabled.
The probe has no microphone scope and makes no accuracy claims.

At 16:25 CEST, both GPU modes returned `gpu_busy`, zero requests and `closed=true`.
These busy outcomes contain **no acoustic latency measurements**. Evidence is
`D:\contextvoice-data\runs\s2-latency\whisper-dev8.json`.
A subsequent native probe produced no completed request and was stopped after
five minutes. Its stall is not a latency sample. A CPU fallback then completed one
warm request in **39,261.96 ms**, including context **5.16 ms**, after warmup
**28,230.23 ms**. CPU cold construction timed out after 90 s. This is an incomplete
CPU diagnostic, not a p95 or a matched comparison (`whisper-cpu-dev3.json`).

### Reserved-window fresh HTTP results

Completed 16:50:33–16:53:42 CEST. Whisper large-v3-turbo, CUDA, ASR hints off,
default conservative fusion, no decisions/LLM. Both workers closed normally and
released their GPU leases. HTTP used the merged main server after `0a8d966` and
the mic patch; pipeline/worker were this branch's `a731402`. No transcript replay.

The new **12-second MIT Python human clip** `mit-python-l1-0134110.wav` was repeated
eight times per process with fresh ASR. This establishes a small latency diagnostic,
not human-speech accuracy or a diverse workload result. Project context had 500
terms and was collected before startup. Each request performed context checking
and copying; the final two requests forced full collection.

- Cold cache-hit requests: wall p50/p95 **4470.98/7892.68 ms**, n=6;
  context **7.05/9.34 ms**. First cold request **8956.05 ms**.
- Eager warm cache-hit requests: wall p50/p95 **677.17/1054.37 ms**, n=6;
  context **9.00/13.87 ms**. First warm request **1146.09 ms**.
- Eager warm full-refresh requests: wall p50/p95 **1531.49/1583.89 ms**, n=2;
  context **909.79/939.03 ms**.
- All eight warm requests, including refresh: wall p50/p95 **728.23/1548.96 ms**.
  The full sample therefore narrowly exceeds the 1.5 s p95 target.

Warm startup readiness was **7309.94 ms**, plus **1180.02 ms** of context preparation
before startup. Cold readiness was **101.30 ms**, plus **1205.17 ms** of context prep;
it deferred native loading to the first recording. Eager warmup moves native loading
before accepting audio; it does not eliminate startup work. Historical 22 s cold
numbers are not substituted for this run's measurements. Evidence:
`D:\contextvoice-data\runs\s2-latency\whisper-http-human8.json`.

The earlier four-clip synthetic HTTP probe did not precollect. Warm startup took
**7424.38 ms**; its single cache-hit request took **470.65 ms**, while its first
full-context request took **2216.99 ms**. All four warm requests had wall p50/p95
**1714.76/2154.37 ms**. This corroborates full collection remaining on the critical
path, with only one cache-hit sample (`whisper-http-repo4.json`).

An independent real builtin collection of this worktree's 500-term repo context
measured full refresh p50 **1098.73 ms**, p95 **2773.90 ms**, n=3 (including the
first collector import), versus cache-hit p50 **6.20 ms**, p95 **8.11 ms**, n=12.
This is context-only timing, not request latency or a before/after comparison.
Source: `D:\contextvoice-data\runs\s2-latency\context-only.json`.

Focused app and app-review checks: **283 passed** with a unique D: basetemp;
scoped Ruff passed. New tests cover eager residency, owner-thread GPU release,
failed startup/retry, parsed-chat changes, dependency/revision delta hooks, ranking
reuse/isolation and offline delayed cloud construction. New dependencies: none.
The real merged heard-first package also produced `ask` for `cloud → Claude`,
preserved output `cloud`, and emitted `p=null` using injected ASR, without network.
LLM/cloud spend: **$0**. Human accuracy, real ranking/T3 end-to-end latency,
microphone/paste and cloud requests remain unmeasured here. Next product work should
prepare/reuse live T3 context off the request path, then measure a diverse fresh
human workload including background-context startup and refresh behavior.
