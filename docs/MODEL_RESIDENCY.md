# Interactive ASR model residency

The default remains `PipelineOptions.keep_model_loaded=False`. GPU ASR models
release after each clip. Warm residency requires explicit opt-in for the local
HTTP server or local desktop client:

```powershell
python -m contextvoice.cli serve --warm-model --asr whisper --device cuda
python -m contextvoice.cli desktop --warm-model --asr whisper --device cuda
```

`--asr parakeet` also supports the existing ASR `session()` contract. A custom
ASR must implement that contract or the first transcription returns an
actionable error telling the user to remove `--warm-model`. The flag applies to
interactive commands only. With `desktop --server-url`, enable it on `serve`;
the desktop client rejects its own `--warm-model` rather than pretending to
configure server lifetime. HTTP request parameters cannot change residency.

Warm mode retains **only ASR**. It makes no phonetic model residency or latency
claim. ASR hints stay off and fusion stays conservative unless independently
selected. It does not enable cloud use, clipboard delivery, or recording.

## Lifetime and exclusive GPU use

One dedicated model thread owns construction, session entry, inference,
session exit, and owned pipeline closure. Startup, health reads, context
precollection/refresh, and invalid audio do not enter a session or load ASR.
The first validated ASR stage lazily enters `engine.session()`; that cold load
is included in the ASR stage and total pipeline timings. Successful subsequent
clips reuse it until shutdown.

For CUDA, the session **exclusively holds the shared `gpu_lock` and model VRAM
between clips**, including idle time. Other GPU users must wait until the
interactive session releases it. Enable this only during an agreed exclusive
GPU slot. There is no automatic idle timeout. Ctrl+C or normal server/desktop
shutdown stops admission, drains accepted work, then exits the ASR session on
the same model thread. Exit also happens for caller-owned/injected pipelines;
their remaining resources stay caller-owned.

Uncaught job failures release the session through ASR's existing exception
cleanup, which clears failed native backend references before unlocking.
Async cancellation cannot interrupt native inference: admission stays held
through inference and session cleanup, even after repeated cancellation.
The next request lazily loads again. Queued jobs drain during shutdown;
concurrent shutdown callers all wait for cleanup. Synchronous nested worker
calls execute inline on the model thread and ASR sessions remain reentrant.
A caught nested failure does not release an outer session still in use.

Programmatic interactive use:

```python
options = PipelineOptions(keep_model_loaded=True, asr="whisper", device="cuda")
worker = PipelineWorker(create_pipeline(options))
try:
    result = worker.call("transcribe", audio, 16000)
finally:
    worker.close()
```

Use `worker.close()` from the caller thread. Direct synchronous `Pipeline`
calls retain their existing per-call ASR behavior; the interactive worker owns
the warm lifetime. Always close programmatic workers.

`GET /health` includes the configured option in `engines` and an
`asr_residency` snapshot: `enabled`, `state` (`disabled`, `idle`, `loading`,
`resident`, `releasing`, `closed`), `session_active`, resolved `device`, and
`gpu_exclusive`. The snapshot never resolves `auto` or imports a model.
`resident` describes an entered ASR session; `gpu_exclusive` is true only when
that session reports CUDA. A custom session without `effective_device` reports
an unknown device rather than claiming GPU residency. `busy` describes request
admission separately and can be false while the GPU is exclusively resident.

## Evidence and authorization

The supplied actual12DEV app Whisper per-clip-release baseline is p50/p95
2471/4466 ms, with 0/12 clips below 1500 ms. Cold loading/release motivates
this opt-in; it does not establish product warm-mode performance.

The lead's separate retained-session diagnostic artifacts are
`D:/contextvoice-data/runs/performance-gpu/whisper-session-pipeline-dev12.json`
and `parakeet-session-pipeline-dev12.json`. Those benchmarks are distinct from
the new interactive worker lifetime. Exact owner-reported statistics and a
product-path comparison are pending; no measured speedup or default change is
claimed here.

Offline app tests use fake native backends and a temporary real FileLock.
They verify exclusive locking, destruction before unlock, matching session
entry/exit threads, lazy loading, nested calls, exception retry, repeated
cancellation, shutdown drain, and CLI/health behavior. No actual GPU/models,
microphone, paste, cloud calls, downloads, or installations are needed.

This worker's real GPU/model execution requires the lead authorization file
`D:/contextvoice-data/runs/model-residency/gpu-authorized.json`, containing an
explicit grant and agreed test slot. File presence alone is not permission if
the contents do not authorize the planned run. The gate is a worker execution
policy, not a hard-coded end-user application requirement. After the baseline
batch completes, request a short exclusive slot for actual12DEV through
`PipelineWorker`/HTTP with warm mode off/on; report first-use separately from
cached clips, end-to-end p50/p95, clips under 1500 ms, transcript equality,
and post-shutdown lock/VRAM release before considering any default change.
