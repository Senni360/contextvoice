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

## Original T3 background and composer-session follow-up

Checkpoint completed before 17:40 CEST on 2026-10-13. Worker H merged main
`7af49f7` into `w/s2-latency`; only this document, the new
`scripts/app_latency_live_s2.py`, and `tests/app/test_latency_live_s2.py` are
owned by this follow-up. The actual app API is `PreparedT3Context.consume(key)`,
not `get`; the composer RAM store uses `ContextSessionStore.get(id)`.

The harness opens the **original** `~/.t3/userdata` database through the actual
`T3ContextProvider`, `source_mode=readonly`, `mode=ro`, no `immutable`, and a
connection-local **25 ms busy timeout**. It does not copy the DB or perform
migrations, checkpoints, persistent settings changes, writer tests, or installed
app modifications. All outputs are counts/timings/fixed status codes on D:;
chat, terms, thread IDs, project paths, session IDs and exceptions are never
printed or saved. Sanitized chat from two actual snapshots stays in RAM while
testing composer registration, retrieval and an updated selected-thread payload.

Run with the shared Python, the worktree sources and main's environment:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = 'D:\contextvoice-data\tmp'
$env:TMP = $env:TEMP
& D:\contextvoice-data\venv\Scripts\python.exe scripts/app_latency_live_s2.py --repo $PWD --samples 1000 --refreshes 40 --http-samples 100 --output D:\contextvoice-data\runs\s2-latency\live-original-final-20261013.json
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/app/test_latency_live_s2.py tests/app/test_t3_live.py tests/app/test_context_session.py -q --basetemp D:\contextvoice-data\tmp\s2-latency-live-unique-check
```

`--repo` explicitly adds this worker's real bounded repository collection to
the actual T3 bundle. Omit it for the provider-selected project's usual behavior.
Initial selection is recent-thread inference; subsequent samples pin that exact
ID. Selection never proves UI focus. Ranking is off. The harness instruments
provider opens by thread and rejects all copy attempts. Hotkey fetches call the
real detached-copy path, not a metadata-only lookup. The loopback HTTP server
uses the actual app/worker with **empty injected ASR and 100 ms generated
silence**; those numbers are transport/context overhead, not actual speech,
human accuracy, model latency, microphone or paste acceptance.

First full run (`live-original-repo-20261013.json`, begun 17:21:54 CEST):

- Original readonly snapshots: n=44, wall p50/p95 **21.44/28.61 ms**, maximum
  **1620.16 ms**; DB read **20.55/27.72 ms**, maximum **1480.83 ms**. These
  include inferred selection and concurrent refresh outliers, without exclusion.
  Pinned snapshots execute five context queries plus one schema SELECT (six
  SELECTs total); inferred selection used nine in this observed state.
- Initial T3 + repo readiness: **1544.61 ms**. This excludes Python import
  startup and ASR loading. Prepared bundle: **739 terms / eight snippets**;
  actual T3 payload: **20 messages / 10,440 chars / nine touched files**.
- Detached ready fetch: n=1000, p50/p95 **5.75/9.94 ms**, maximum **17.83 ms**,
  all 1000 below 50 ms. Fetch while an actual refresh overlaps: n=1000,
  **5.60/11.03 ms**, maximum **105.31 ms**, **999/1000** below 50 ms.
- Fetch during a held refresh: n=1000, **5.69/10.78 ms**, maximum **31.87 ms**.
  The provider first reads the actual DB, then the harness holds publication;
  this simulates a stalled background job, not a writer-concurrency experiment.
- Stale and missing fetches: n=1000 each, all unavailable; p95
  **0.0069/0.0035 ms**. Staleness deliberately shortens the age limit after
  reading real data; it does not wait out the production 30-second default.
- Direct composer registration: n=1000, **11.78/18.66 ms**, maximum **73.05 ms**;
  detached get: n=1000, **1.90/4.02 ms**, maximum **16.27 ms**. Two real
  thread sessions remain isolated after a fresh registration reduces one
  thread's payload from 20 messages to one (256 to 87 terms). Mutating a
  returned bundle leaves stored data unchanged. Missing and expired IDs fail
  closed; expiry uses an injected monotonic clock advanced 61 seconds.
- Loopback prepared request: n=100, **12.12/18.51 ms**; context consumption
  **6.39/9.97 ms**. Composer registration HTTP: **16.15/27.81 ms**; subsequent
  audio request **6.35/8.08 ms**, consumption **2.44/3.68 ms**. Registration
  and audio are separate requests; do not add their percentiles. All 200 audio
  requests returned 200; missing session returned 503 with zero ASR calls.
- Measured hotkey/HTTP foreground DB connections **0**, copy attempts **0**;
  background providers and HTTP server closed. No GPU/models/paid calls or new
  dependencies. Focused readiness/session/harness checks: **54 passed**.

The <50 ms context goal is supported at p95, **not as an every-call guarantee**:
the overlapping refresh had a 105.31 ms fetch and direct registration had one
73.05 ms tail. No foreground DB I/O was observed; scheduling/GIL/lock effects
were not separately traced. A strict worst-case requirement needs app-owner
work on copy/lock scope and additional contention measurements. Worker H has
not changed shared app files. These runs also do not measure real selected
browser-composer interaction, default embedding ranking, or actual speech with
prepared T3 context; the earlier eight human HTTP samples remain repo-only.

Final repeat (`live-original-final-20261013.json`, begun 17:24:28 CEST):

- Original readonly background snapshots: **n=43**, wall p50/p95
  **21.99/31.12 ms**, maximum **36.14 ms**; DB read **20.93/29.77 ms**,
  maximum **34.94 ms**. Initial T3 + repo readiness **1057.73 ms**.
- Forced full background preparation, including repository rebuilding:
  **n=41**, p50/p95 **1108.51/1238.46 ms**, maximum **1334.31 ms**. This
  cohort includes the initial pinned cache hit. The long cost is off the hotkey
  path. Explicit refreshes intentionally rebuild the repo; default incremental
  five-second scheduling is not a separate measured cohort here.
- Ready detached fetch **6.07/10.01 ms**, maximum **23.25 ms**; actual
  overlapping refresh **6.02/10.32 ms**, maximum **22.99 ms**; held refresh
  **6.13/11.01 ms**, maximum **23.98 ms**. Each cohort has **n=1000**, all
  samples under 50 ms, zero unavailable. Bundle still **739 terms / eight
  snippets**. The first run's 105.31 ms outlier remains part of the evidence.
- Direct session registration **12.85/18.86 ms**, maximum **29.60 ms**;
  detached get **1.99/3.70 ms**, maximum **10.56 ms**, **n=1000** each.
  Both real-thread isolation and updated-payload checks pass. Obtaining the
  second real thread snapshot is setup DB reading, outside session/hotkey
  samples; session registration/get themselves never read the DB or repo.
- Loopback prepared audio request **11.79/18.22 ms**, context consumption
  **6.17/9.46 ms**; composer HTTP registration **15.98/21.69 ms**, subsequent
  audio request **6.43/10.16 ms**, consumption **2.40/4.28 ms**, **n=100** each.
  All 200 successful audio requests return 200. Missing session, stale prepared
  context and missing prepared selection each return **100/100 HTTP 503**,
  with **zero ASR calls**; request p95 **2.94/3.04/2.90 ms** respectively.
- Foreground hotkey/HTTP DB opens **0**, DB copy attempts **0**. Both detached
  copy checks pass; missing/expired direct sessions fail closed. Owned server,
  refresher and worker shut down normally. No GPU use, paid calls, installs,
  dependencies or shared app edits. Final focused checks **54 passed**; scoped
  Ruff passed. Numbers remain synthetic-ASR HTTP overhead and real-context
  timing only, without an acoustic or microphone/paste claim.
