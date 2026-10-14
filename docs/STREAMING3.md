# Sprint 3 incremental local transcription

`contextvoice.app.streaming.StreamingSession` is a real background transcription
primitive. Audio arriving while ASR/correction runs is coalesced into the next
latest window. It never queues an unbounded list of obsolete inference jobs.
Two consecutive timestamped hypotheses must agree before words become immutable;
the newest second of speech remains provisional. Later ASR windows contain only
uncommitted audio plus 600 ms of acoustic boundary overlap. Stop runs final ASR
and correction on that remaining window, rather than the full recording.

This is chunked local Whisper, **not provider realtime ASR**. No OpenRouter audio
stream transport is implemented or claimed. This worker has a zero cloud budget.
No labels, current T3 sent messages or future messages are used by the primitive.
Stable prefixes are an ASR heuristic, not a gold accuracy or safety guarantee.

Explicitly construct Whisper with `language=None` for personal English/Dutch/mixed
dictation: its existing default is English. Auto-detection does not establish
dialect accuracy or reliable code-switching. Replay reports baseline-heuristic
language strata separately and records Whisper's detected window language codes.

## Product API

```python
from contextvoice.app.streaming import StreamingSession, StreamingConfig
from contextvoice.asr.whisper import WhisperEngine

# Freeze strictly preceding context before recording. Each session owns its engine.
engine = WhisperEngine(device="cuda", language=None, local_files_only=True, lock_timeout=10)
stream = StreamingSession(engine, ctx=prior_context, config=StreamingConfig())
stream.push(mono_float32_16k_chunk)  # safe from capture thread; copies samples
view = stream.snapshot()           # stable_text, provisional_text, committed_s
result = stream.stop(timeout_s=15) # text, raw_text, status, stop_latency_ms, metrics
stream.wait_closed(timeout_s=15)   # required before engine reuse / GPU cleanup claim
```

Default chunk/hop is 3 seconds, holdback 1 second, overlap 0.6 seconds, audio limit
120 seconds, idle timeout 15 seconds. Rejecting an oversized push changes no state;
call Stop on accepted audio, or cancel. `cancel()` and Stop timeout invalidate late
results immediately. Native inference is not forcibly killed; `wait_closed()` may
return false while it drains. UI code must check `result.status == "complete"`.
Other statuses are `timed_out`, `cancelled`, `idle_timeout`, `failed`.

Whisper's retained `engine.session()` is entered on the owner thread and uses
`gpu_lock()` internally, including loading, inference and cleanup. Never hold a
caller-thread GPU lock around this API. The recording retains the GPU lease until
Stop/cancel/idle timeout; sprint measurements must use short cohorts so other
workers can acquire it. Set `retain_model=False` to release between ASR calls;
the corresponding cold reload latency is a different configuration.

The session copies context at construction and performs no persistence or logging.
Text fields are omitted from dataclass repr. Errors expose fixed stage/type codes
only; raw exception messages, tracebacks and provider input are not returned.
Engines without word timestamps stay entirely provisional until Stop. An engine
losing timestamps after committing a prefix fails visibly rather than duplicating
an overlapped full transcript. Empty audio never loads the model.

## Warm model ownership and paced replay

Cold startup can dominate short recordings. A public zero-audio diagnostic on
this machine measured model construction 50.636 seconds and first silence
inference 6.572 seconds. The first four cold real DEV attempts failed (two GPU
acquisition failures and two Stop timeouts); no successful latency distribution
exists for that configuration. All its records remain saved separately.

`StreamingModelWorker` owns one warm engine on one thread across a bounded cohort:

```python
from contextvoice.app.streaming import StreamingModelWorker

with StreamingModelWorker(engine) as owner:
    startup = owner.warmup(timeout_s=90)  # separate startup measurement
    stream = StreamingSession(owner, ctx=prior_context)
    # push real capture chunks; then stop and wait_closed before another stream
    # Leaving the owner context drains accepted work and releases its GPU lease.
```

Do not run an unattended retained cohort during the sprint. Only one active
stream may use this owner; neither an external caller-thread GPU lock nor a
second ASR session should be added. `owner.close(timeout_s)` reports false if
native work has not drained; this does not establish GPU cleanup.

The executable replay prewarms once, paces real copied audio in 100 ms chunks,
then records actual Stop call wall time including any in-flight incremental job
and final ASR. It has one concurrent clip, defaults to a 180-second wall budget
including model startup, and retains explicit skips/failures. It performs no
correction, cloud calls or accuracy scoring. Audio file decoding/resampling is
preparation before capture playback, not included in this component boundary.
There is no upload/HTTP stage in the local configuration.

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/streaming_replay.py --split dev --per-language 2 --language auto --out D:\contextvoice-data\runs\s3-v-stream\dev-auto --wall-budget 180
```

`records.jsonl` is private and compatible with U-eval/review: id, arm,
engine_family=whisper, reference_exclude_families=[whisper], text, status=ok|failed|
skipped, client_latency_ms, latency_kind, and detailed component metrics. Gold
rescoring can consume this file together with other saved arms. `summary.json`
contains aggregates only. `process.json` publishes the owned PID and phase, so
the next worker knows when the cohort released its GPU session. English,
Dutch/mixed and uncertain groups use R's unchecked app-transcript language
heuristic, with Whisper window-language evidence saved separately. No dialect or
human language verification is claimed. Explicit English-only replay excludes
all other groups.

## Incremental correction hook

An optional `correct(transcript, ctx, stable_prefix, final) -> str` callback returns
**only** the corrected new chunk. Word timestamps passed to it are absolute within
the recording. It runs on the same background thread as ASR. Correction errors
retain heard text and return a sanitized issue code. Already committed text is
not rewritten. Cloud opt-in, provider guard and proposal gating belong to the
callback, rather than being implied by creating a streaming session.

V-fast uses cumulative raw text. Once that worker's module is integrated:

```python
from contextvoice.app.streaming import IncrementalCorrectionAdapter
from contextvoice.resolve.incremental import IncrementalResolver

resolver = IncrementalResolver(prior_context, allow_cloud=True, gate_fn=proposal_gate)
stream = StreamingSession(engine, prior_context,
                          correct=IncrementalCorrectionAdapter(resolver))
```

Use one resolver and adapter per recording. `adapter.last_result` exposes the
resolver's proposal/status to product review. The streaming worker has made no
paid correction calls; this snippet is an integration contract.

## Verification and measurement status

Offline synthetic timestamp fixtures: 29 streaming tests passed; combined with
V-fast's existing 23 tests, 52 passed. Ruff checks pass. They exercise real owner
thread inference, stable agreement, tail-window truncation, timestamp drift,
correction seams, coalescing, audio/context validation, timeout/cancel stale-result
suppression, GPU-session thread ownership, idle release and privacy-safe errors.

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/streaming -q --basetemp D:\contextvoice-data\tmp\s3-v-stream-tests
```

## Measured real DEV replay

Saved aggregates: `D:\contextvoice-data\runs\s3-v-stream\dev-auto-v2\summary.json`.
Private transcripts remain in that directory's `records.jsonl`, never in git.
Frozen R DEV date split, ID-order selection within language strata, duration
12–45 seconds, at most two clips per stratum: five clips qualified (two English,
two Dutch/mixed, one uncertain). Selection does not use transcript accuracy or
silver confidence. Configuration stayed at chunk 3 s / holdback 1 s / overlap
0.6 s. All five completed without issue codes, 38 real incremental/final window
decodes, zero cloud calls. The session captures copied real audio at 100 ms pacing
with actual background CUDA Whisper; nothing mocks ASR or inserts an ASR delay.

Actual Stop-to-returned-local-text wall time, successful clips, numpy linear
percentiles (small cohorts; no population claim):

| Baseline-heuristic stratum | n | p50 seconds | p95 seconds |
|---|---:|---:|---:|
| Overall | 5 | 0.643 | 1.132 |
| English | 2 | 0.620 | 0.640 |
| Dutch/mixed | 2 | 1.051 | 1.173 |
| Uncertain | 1 | 0.610 | 0.610 |

Whisper detected `en` on 22 windows and `nl` on 16. This is provider/model
language evidence, not human language/dialect gold. The uncertain clip's five
windows selected English. No clip was English-forced. Median final ASR window
was 5.05 seconds of audio including boundary overlap; median committed fraction
immediately before Stop was 65.7%. In-flight incremental work can commit more
words while Stop waits, and its time is included in the measured Stop wall time.
All streams drained and the owner model released. Cohort wall time including
startup was 131.932 seconds; explicit model warmup was 23.667 seconds.

These **raw local ASR component** times exclude correction, physical microphone
capture, audio encoding/upload/HTTP (absent in this local path), and composer
delivery. They do not establish full Stop-to-editable product latency. The four
earlier cold DEV failures remain in `dev-auto-v1`: two acquisition failures and
two Stop timeouts; one stream had not drained at its bounded wait boundary, and
its owned process subsequently exited. Do not combine warm successes with cold
failures into a success-only product claim.

Held-out TEST replay, correction-enabled end-to-end latency, physical microphone,
composer delivery, TermAcc/WER, genuine wrong changes and gold accuracy are **not
measured**. No app output, T3 sent message or same-family ASR result is used as a
reference. Existing U-eval gold rescoring can consume `dev-auto-v2\records.jsonl`
after the user review pack is completed, retaining family exclusions and failures.
