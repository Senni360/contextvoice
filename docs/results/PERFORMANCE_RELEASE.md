# Performance release: CPU harness results, CUDA pending

2026-10-12. Worker `w/performance-release`; shared CUDA-complete venv.
Read `docs/PERFORMANCE.md` for commands and measurement definitions. All actual
JSON/WAV/model artifacts remain on D:. Spend $0; no new dependencies. No app,
ASR, shared contract or dependency files were edited.

## Frozen sample

`D:/runs/performance-release/dev-selection.json`: twelve complete DEV clips,
eight Kokoro synthetic voices, durations **4.864–5.120 seconds**. Selection uses
duration distance and ID within sorted-speaker round robin. Reference text,
targets and observed recognition quality do not enter selection. Frozen manifest
SHA256: `20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d`.
Manifest and selected WAV hashes are verified before each run. No held-out data
was inspected or used to choose settings.

## Actual measurements

Tiny settings: local cached tiny.en, CPU int8, beam1, 16 context hints,
temperature0, VAD enabled, app auto fusion, no phonetic/decoder/resolver stages.
Every request includes file/body decode and serialization. Context is collected
from real cloned repositories through the app collector, never reference hints.

**Full twelve-clip Pipeline session**, `tiny-pipeline-session-dev12.json`,
36 requests across fresh/cached/provided context. One explicit model load took
**371 ms** before the first inference. First fresh request took **2,249 ms**.
The other eleven fresh requests had p50/p95 **2,235/3,051 ms**, TermAcc **31.25%**
and micro WER **33.61%**. Because the first clip is separated, this fresh summary
does not have the same target denominator as the complete cached group.

All twelve cached requests had p50/p95 **960/2,233 ms**, strict TermAcc **33.33%**,
micro WER **34.35%**, and **0.917** inserted context terms per request. **9/12**
were below 1,500 ms. Real precollection median was **589 ms**; including this
work gave p95 **3,047 ms**. Provided context had p50/p95 **1,007/2,233 ms** and
the same quality scores; including precollection gave p95 **3,010 ms**.
An explicit session is measured here; it is not default GPU serving behavior.

Sampled current-process peak RSS was **302.37 MiB**; Windows lifetime peak
working set was **310.24 MiB**. Final RSS was **118.49 MiB**, rather than returning
to pre-import RSS. Model release took **36.6 ms**, the engine reported unloaded,
and the app worker closed. External process wall was **82,606 ms** (wrapper
stdout; that version did not yet persist external wall into JSON).

**Actual loopback HTTP**, `tiny-http-smoke.json`: six frozen clips/six voices,
two repeats per fresh/cached condition, 24 requests. First fresh request was
**2,396 ms**. Subsequent fresh p50/p95 was **2,145/2,995 ms** (11 requests).
Cached p50/p95 was **958/2,618 ms** (12 requests), strict TermAcc **22.22%**, WER
**36.51%**, inserted context terms **1.5/request**. Cached precollection median
was **501 ms**; p95 including preparation was **2,957 ms**. HTTP health became
available after **1,516 ms of script elapsed time**, before any model inference;
this is route readiness. Sampled peak RSS **329.82 MiB**. Model release **43.8 ms**;
server thread exited, engine was unloaded and worker closed.

**Actual CLI**, `tiny-cli-smoke.json`: two fresh-process invocations of
`python -m contextvoice.cli transcribe`, frozen clips 1–2. Full process wall
was **3,384/3,862 ms**. Includes interpreter/import/model startup and teardown;
there is no warm CLI inference claim. Child memory was not measured. CLI and the
earlier six-clip Pipeline smoke overlapped during harness development, so those
timings are diagnostic only. The full twelve-clip session and six-voice HTTP
runs were sequential with respect to this worker; other workers may still cause
machine contention. No controlled-idle-host claim is made.

**Native CPU cancellation**, `tiny-native-lifecycle.json`: cancelling a real
Tiny request waited **1,010 ms** for active inference to drain. Still draining
after 20 ms; cancellation then reached the caller. Close took **23.7 ms**,
unloaded the model and emptied context entries on the same model thread. New
work was rejected after close. Native inference is drained, not preempted.

## Verification and release objections

Ten offline tests pass: selection ignores quality and excludes test rows;
insufficient voices/durations fail; frozen files cannot be overwritten and
changed audio fails hash verification; outputs cannot escape the owned D:
directory; GPU authorization gates work; percentiles and micro quality remain
independent; real Pipeline context status distinguishes fresh/hit/provided;
worker cancellation drains a blocking engine; benchmark session entry,
inference and release all use one worker thread; the external-bound wrapper
refuses modifying an existing result before launching a child. Ruff and whitespace checks pass.
Synthetic offline engines are never included in actual performance JSON.

**Release latency-plus-quality is not established.** CPU Tiny misses the 1.5s
p95 target and strict identifier quality is poor. No numerical quality acceptance
threshold was assigned. These are DEV and small-sample synthetic-voice results,
not human dictation or population tail guarantees. Default app GPU behavior
releases each model after a clip; its subsequent requests cannot be called warm
model requests until that serving behavior is separately measured or changed.

GPU memory, CUDA Parakeet/Whisper multi-clip app performance, the optional
Whisper beam/compute matrix, GPU native cancellation, CUDA CLI startup, and a
frozen winning release configuration are **pending**. The lead authorization
file `D:/runs/performance-release/gpu-authorized.json` was absent at delivery.
No CUDA inference or GPU downloads were attempted. Harness supports authorized
bounded app/session Pipeline and loopback HTTP batches with worker-thread GPU
locks, per-stage/quality outputs and device-wide nvidia-smi sampling. CUDA CLI
is not yet implemented; CPU CLI smoke is explicit.

Latest instrumentation additionally records effective engine settings/package
versions, repo HEAD/dirty state, per-request context hashes, result-ready script
elapsed time and wrapper process wall. Earlier actual JSON preserves the exact
implementation hashes used, rather than being relabelled as final harness runs.
`tiny-final-http-check.json` verifies this instrumentation with two clips/four
real requests: both fresh/cached context hashes match for each clip, repositories
are clean at the documented corpus commits, cleanup succeeds, and external wall
is persisted (**15,383 ms**). It is a functional rerun, not additional release evidence.
