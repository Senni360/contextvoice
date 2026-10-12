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

## Actual product HTTP episode: partial, 2026-10-12

The lead granted warm Whisper/Parakeet with a total 180-second cap after DEV64
readiness. This worker acquired the normal shared GPU lock before launching;
no baseline process was interrupted. Measured product revision is
`3cb6f9283a67a265f3940b38a5a711ae81608d75`, rebased onto main `239a9b8`, including
the residency merge `bbb5638`. The episode ran 19:07:52–19:09:53 CEST,
**120.391 seconds**. Both children exited normally, without forced termination;
the real GPU lock was acquirable after each exit. No second GPU episode ran.

Whisper returned **8/12 cached-context requests**, covering 12 of the frozen
cohort's 18 targets. First model use took **22,088 ms**. All eight returned cache
hits, ASR hints disabled, conservative auto fusion, and no pipeline warnings.

| Whisper scope | n | p50 ms | p95 ms | <1500 ms |
|---|---:|---:|---:|---:|
| Cached HTTP, including first load | 8 | 418 | 14932 | 6/8 |
| Steady cached HTTP, first load excluded | 7 | 409 | 1285 | 6/7 |
| HTTP plus each explicit precollection, including first load | 8 | 2905 | 22332 | 3/8 |
| Steady HTTP plus explicit precollection | 7 | 2611 | 12907 | 3/7 |

Explicit precollection itself has p50/p95 **2495/11694 ms** on these eight
requests. The useful steady HTTP result excludes that cost; the accounted
distribution includes it and does not meet the 1500-ms target.

On the eight completed requests, final product **TermAcc is 3/12 = 25.00%**,
mean **TermFA 7/8 = 0.875**, pooled **WER 30/84 = 35.71%**. The matching base ASR
has **1/12 = 8.33%** TermAcc, the same 7 false insertions, and WER
**33/84 = 39.29%**. Context hashes and base text match the earlier plain session
diagnostic **8/8**; final product text matches **6/8**. Conservative fusion
restores `ServerOptions` and `SessionMixin` on the two changed rows. These are
the same input clips and context bundles; the measured quality covers only this
partial cohort, with no complete DEV12 or held-out improvement claim.

Whisper's watchdog stopped the server during the next cached precollection;
the client received `ReadError`. The ninth identity/route is inferred from
fixed iteration order because the measured harness did not persist in-flight
metadata. Its fresh cohort is **0/12**. Parakeet's first transcription hit the
measured harness's **35-second HTTP read timeout**; it has **0/12 cached and
0/12 fresh** scored requests. A timeout is not a zero latency/quality result.
Parakeet inference drained during graceful shutdown. Both owned workers report
`closed` and adapter instance cleared. Whisper's retained native object reports
`loaded=False`; Parakeet's direct native snapshot is **null/unobserved** because
no request completed. Its process exit and lock release are verified. No
device-wide VRAM attribution or Parakeet native-property observation is claimed.

Cold default product HTTP, full warm DEV12 fresh/cached, and actual GPU
cancellation: **unmeasured**. The authorization covered warm only. There is no
joint complete quality/latency success, and default residency remains false.

CPU mocks test actual TCP requests, lazy health/precollection/invalid requests,
cache refresh/hit, fusion, opt-in residency, shutdown, and cancellation admission.
Both real GPU servers returned invalid statuses **422/422/415** before creating
any ASR instance; health remained idle. A TCP disconnect and an ASGI cancellation
have different semantics: accepted inference can finish and stay resident after
a socket disconnect; explicitly cancelled tasks drain and release. That
cancellation claim is CPU mocked. Post-measurement tooling now persists the
in-flight request, captures a first-timeout engine before lifespan cleanup, and
allows cold first-load to wait within the episode watchdog rather than imposing
35 seconds. The correction has an offline lost-first-response regression; it
does not retroactively change the observed GPU evidence.

Artifacts: `D:/contextvoice-data/runs/warm-http/{whisper-warm,parakeet-warm}.json`,
matching `.supervisor.json` files, `gpu-started.json`, `gpu-complete.json`,
`lock-admitted.json`, `prepared.json`, and `summary.json`. Regenerate the evidence
summary with `python scripts/warm_http_report.py`; this runs no inference and
records source artifact hashes. Temporary files and all raw evidence remain D:.

Inherited plain pipeline diagnostic is a separate scope: retained cached
Whisper p50/p95 377/1035 ms; Parakeet 190/898 ms. Per-clip-release cached pipeline
p50/p95 2471/4466 and 7183/8529 ms. Its HTTP attempt failed with zero completed
requests. Those numbers are not the guarded product HTTP comparison requested
here. The fresh and cached inputs must remain identical for any quality claim.

New dependencies: none. Shared-file changes: none. No JavaScript changes.

Final scoped offline verification: **35 tests pass**, including the new
lost-first-response cleanup regression; Ruff and `git diff --check` pass.
Run with the shared Python and `PYTHONPATH` shown above, with acoustic devices
hidden and HF/Transformers offline. The measured GPU artifacts retain the old
35-second read-timeout behavior; post-measurement instrumentation is separately
verified and was not rerun on CUDA.
