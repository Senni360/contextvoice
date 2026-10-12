# Product warm-model HTTP validation

Worker `warm-http`, scope: real HTTP through `create_app(options=...)`, production
ASR selection, `fusion=auto`, conservative policy, ASR hints off, no decoder,
resolver, cloud, microphone, or paste. Default warm residency stays false.

## Frozen inputs and execution

`scripts/warm_http_probe.py prepare` verifies the existing 12 DEV clips, eight
voices, manifest hash, per-file audio hashes, and repository availability from
`D:/contextvoice-data/runs/performance-gpu/dev-selection.json`. No TEST tuning.
Prepare performs no model/GPU execution. Runs, cache, temporary files, child
logs, supervisor stop markers, and JSON evidence live on D:.

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/warm-http/src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/warm_http_probe.py prepare
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/warm_http --basetemp=D:/contextvoice-data/runs/warm-http/pytest -p no:cacheprovider
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check scripts/warm_http_*.py tests/warm_http --no-cache
```

CUDA is blocked until the lead writes an explicit grant to
`D:/contextvoice-data/runs/warm-http/gpu-authorized.json`. Required fields:
`authorized: true`, `worker: "warm-http"`, `engines: ["whisper", "parakeet"]`,
`lifetimes: ["warm"]` (add `"cold"` only if authorized), UTC ISO `not_before`
and `expires_at`, `max_seconds: 180`. A run must fit wholly inside the grant.
The grant is not written by this worker. Earlier workers' grants do not apply.

```powershell
& D:/contextvoice-data/venv/Scripts/python.exe scripts/warm_http_probe.py run --engine whisper --warm --output D:/contextvoice-data/runs/warm-http/whisper-warm.json --max-seconds 180
& D:/contextvoice-data/venv/Scripts/python.exe scripts/warm_http_probe.py batch --warm --max-seconds 180
```

Each hidden Windows child hosts a real loopback uvicorn server. The parent bounds
the process episode, requests graceful shutdown with a stop marker, waits for
native inference/session draining, and records any forced termination honestly.
Shutdown captures native `loaded`, adapter cleanup and worker residency; the
supervisor confirms child exit and probes the real GPU FileLock after exit.
`batch` shares one total 180-second deadline across sequential Whisper/Parakeet
children: Whisper has at most 90 seconds; Parakeet receives only the remaining
slot. It writes `gpu-started.json` / `gpu-complete.json` coordination markers.
Warm CUDA residency reserves the GPU for the entire successful ASR session,
including between requests. No extra model downloads/installations are allowed.

## Measurement protocol

Cached cohort runs first: explicit `/context/refresh` immediately before each
`/transcribe`, allowing cache capacity/TTL to remain product defaults. Fresh
cohort sets `refresh_context=true`. HTTP wall time includes upload, audio
decoding, admission, pipeline, serialization and response receipt, but excludes
reading the already verified WAV from disk. Cached precollection is measured
separately and also added back to each request for an accounted distribution.
All-request percentiles include first model use; steady-request percentiles
exclude that one cold first-use request and clearly state their smaller n.
Percentiles use NumPy's default linear interpolation.

The shared evaluator scores final conservative product output, exact target
matches, context false insertions per utterance, and pooled word errors/reference
words. Base ASR quality is recorded separately. Expected cohort denominator is
12 even when failed requests or the time bound leave an incomplete cohort.

## Current evidence and limits

Actual product CUDA/HTTP latency and quality: **not measured yet**. CPU mocks
test actual TCP upload/response, lazy health/precollection/invalid requests,
cache refresh/hit, fusion, opt-in residency, shutdown release, and cancellation
admission. A TCP disconnect and an ASGI task cancellation have different
semantics: an accepted server job can complete successfully and remain resident
after a socket disconnect; an explicitly cancelled task drains and releases.

Verified 2026-10-12 after rebase onto main `0283414`: 32 combined HTTP/residency
tests pass in 2.57 seconds, Ruff clean. DEV64 readiness now reports complete
(created 18:56:32 CEST). Initial total three-minute GPU slot requested; no
authorization file exists at the time of this checkpoint, so no GPU job ran.

Inherited plain pipeline diagnostic is a separate scope: retained cached
Whisper p50/p95 377/1035 ms; Parakeet 190/898 ms. Per-clip-release cached pipeline
p50/p95 2471/4466 and 7183/8529 ms. Its HTTP attempt failed with zero completed
requests. Those numbers are not the guarded product HTTP comparison requested
here. The fresh and cached inputs must remain identical for any quality claim.

New dependencies: none. Shared-file changes: none. No JavaScript changes.
