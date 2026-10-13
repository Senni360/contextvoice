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
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/app tests/app_review -q --basetemp D:\contextvoice-data\tmp\s2-latency-check
```

The benchmark uses separate cold/warm processes and fresh ASR on exposed synthetic
DEV WAVs. Request wall time includes file decode, normalization, context preparation,
ASR and fusion. It reports startup/warmup separately and forces full context
collection on the final two warm requests. It has no HTTP transport or microphone
scope and makes no accuracy claims. GPU acquisition is nonblocking; each mode has
at most a five-minute window checked between native requests, and closes its worker.
It requires already-downloaded models and disables Hugging Face network access.

At 16:25 CEST, both GPU modes returned `gpu_busy`, zero requests and `closed=true`.
**Fresh cold/warm acoustic end-to-end latency is not yet measured.** Evidence is
`D:\contextvoice-data\runs\s2-latency\whisper-dev8.json`.
A subsequent native probe produced no completed request and was stopped after
five minutes. Its stall is not a latency sample. The lead reserved 16:50–17:00 for
a bounded retry after the human-speech batch releases the GPU.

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
LLM/cloud spend: **$0**. Human speech, HTTP startup integration, real ranking/T3
end-to-end wiring and cloud requests remain unmeasured here.
