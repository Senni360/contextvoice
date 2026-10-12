# Performance release: CPU harness and bounded CUDA DEV evidence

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

## CUDA follow-up: per-clip release versus retained session

Worker `w/performance-gpu`, 2026-10-12. The CUDA-pending statements above describe
the earlier CPU delivery. Follow-up artifacts, raw per-request output, exact
implementation hashes and aggregate `summary.json` are under
`D:/contextvoice-data/runs/performance-gpu/`. The inherited twelve DEV IDs and
audio/manifest hashes are unchanged: eight synthetic voices, 4.864–5.120s.
Each completed configuration has twelve fresh and twelve cached requests,
18 target occurrences and 131 reference words per context group.

ASR hints OFF; plain fusion none; no phones, decoder, resolver or LLM. Whisper
large-v3-turbo beam5/float16 and existing Parakeet CUDA ONNX. Real PipelineWorker
and real repo collection, WAV decode and JSON serialization. Cached context is
precollected before every clip, with a verified actual cache hit. These measure
the default per-clip ASR lifetime; complete conservative auto-fusion serving and
the new production opt-in for residency remain unmeasured.

All numbers below aggregate **all twelve clips**, including each first request;
phase-separated summaries also remain in JSON. p50/p95 is linear interpolation.

- **Whisper per-clip release:** fresh **3,850/5,945 ms**, cached
  **2,471/4,466 ms**, **0/12** cached requests below 1,500ms. Strict TermAcc
  **2/18 = 11.11%**, WER **47/131 = 35.88%**, false context terms **0.750/clip**.
  Cached preparation p50 **569 ms**; p95 including preparation **5,079 ms**.
  First request **6,189 ms**. Model unloaded after every request.
- **Parakeet per-clip release:** fresh **9,311/28,901 ms**, cached
  **7,183/8,529 ms**, **0/12** cached below 1,500ms. TermAcc
  **3/18 = 16.67%**, WER **46/131 = 35.11%**, false terms **0.667/clip**.
  Cached preparation p50 **734 ms**; p95 including preparation **9,647 ms**.
  First request **51,673 ms**, including **48,970 ms** backend load. Across all
  24 loads p50/p95 **6,891/9,061 ms**; release **123/230 ms**.
- **Whisper retained diagnostic:** fresh **1,602/3,128 ms**, cached
  **377/1,035 ms**, **11/12** cached below 1,500ms (maximum **1,730 ms**).
  Quality is unchanged: TermAcc **11.11%**, WER **35.88%**, false terms **0.750**.
  Explicit model session load **9,243 ms**, separate from first inference.
  Cached preparation p50 **574 ms**; p95 including preparation **2,859 ms**.
  Closing the session took **113 ms** and left the engine unloaded.
- **Parakeet retained diagnostic:** fresh **844/2,711 ms**, cached
  **190/898 ms**, **11/12** cached below 1,500ms (maximum **1,595 ms**).
  Quality unchanged: TermAcc **16.67%**, WER **35.11%**, false terms **0.667**.
  Explicit session load **15,916 ms**. Cached preparation p50 **674 ms**;
  p95 including preparation **2,729 ms**. Session close **253 ms**, unloaded.

The resident sessions held one model on one app worker thread and did not load or
release it inside their 24 requests. Entry and release costs are separate from
request percentiles. External process walls were **57,182/51,720 ms** for the
Whisper/Parakeet resident diagnostics. They used a newer main revision than the
cold cohorts; raw text and all quality scores match by clip across lifetimes.
This is diagnostic evidence, not a controlled idle-host speedup experiment.

### Memory, coordination and limitations

Current-process sampled peak RSS, Whisper/Parakeet: per-clip
**2,582/1,375 MiB**; resident **2,115/1,300 MiB**. Corresponding Windows lifetime
peak RSS: **2,610/1,400 MiB**, **2,187/1,303 MiB**. Resident final RSS remained
**1,063/1,128 MiB** before interpreter exit; model unloading does not reset
import/runtime allocations.

Device-wide GPU baseline/peak/post-release: per-clip Whisper
**1,913/4,358/2,214 MiB**, Parakeet **1,917/4,694/2,030 MiB**; resident Whisper
**1,370/3,721/1,481 MiB**, Parakeet **1,370/4,221/1,483 MiB**. These include the
desktop and baseline worker, and the last sample precedes interpreter exit.
One Parakeet per-clip nvidia-smi sample timed out; sampled peaks can miss spikes.

Baseline normal unlock took **130.5s** before the original episode. It later
reacquired between cohorts, causing the actual Whisper HTTP GPU worker to time
out **before any transcription**. HTTP route startup is measured separately;
zero-request HTTP is not a latency sample. Parakeet HTTP was skipped after the
lead prioritized resident diagnostics. No extra per-clip reload work occurred
under the extension. The baseline owner subsequently drained its normal batch
and stopped the active loop, making the resident slot exclusive for GPU work.

The original episode used less than its 590s bound but ended with a failed shared
lock availability probe. The authorized resident extension ran **109.0s** and
ended **18:48:37 CEST**, before the absolute **18:49:15** deadline. Final marker:
`gpu-complete.json`, `resident_extension_complete=true`, all inference children
exited, both resident engines unloaded and workers closed. Matrix status remains
**partial** because HTTP was not measured. No GPU work followed this marker.

First Whisper per-clip load/release event detail is excluded due a mutable-log
alias fixed for subsequent children; its wall times/quality/unloaded checks remain
valid. Cold reports were at `106dbef`/`6bb9708` on main `0a43eaa`; resident reports
at `a142171` after rebasing newer app/acoustic changes. Exact app/ASR/performance
source hashes and package versions are preserved in each raw report. Rebased
delivery does not relabel those measurements as the latest production revision.

**Joint release success is not established.** Cached retained request p95 is
below 1.5s in this tiny sample; default per-clip release and fresh collection
miss it, and including real preparation also misses it. Identifier recovery is
poor and no numerical quality threshold was assigned. No TEST was read or used
to tune settings, no winning release config was selected, and human dictation,
population tail latency, CUDA CLI/cancellation and real resident HTTP remain
pending. Spend **$0**, no new dependencies, models, installs or shared-file edits.
