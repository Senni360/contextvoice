# Sprint 3 fast incremental correction

`contextvoice.resolve.incremental` provides a synchronous, text-only session for
the streaming worker. It requires `allow_cloud=True`; run it off the UI thread.
No ASR, GPU, app data access, network on import, or new dependencies.

For the V-stream chunk callback, use
`StreamingCorrector(ctx, allow_cloud=True, config=...)` directly as
`StreamingSession(..., correct=corrector)`. It implements
`(transcript, ctx, stable_prefix, final) -> corrected_chunk_only`; the later
callback ctx is ignored because the constructor already froze prior context.
`corrector.last_result` provides the call's proposal, timings and status.

```python
from contextvoice.resolve.incremental import IncrementalConfig, IncrementalResolver

# ctx contains only context from BEFORE this utterance.
with IncrementalResolver(ctx, allow_cloud=True,
        config=IncrementalConfig(model="google/gemini-3.1-flash-lite")) as session:
    view = session.update(cumulative_asr_text, stable_until=stable_character_offset)
    done = session.update(final_asr_text, final=True)
    editable_text = done.text
```

The caller owns stability detection. `stable_until` is a character boundary in
the cumulative **raw** ASR text, monotonically increasing and outside words.
Unstable text is displayed but never sent. Each request corrects only the new
stable tail; at Stop `final=True` sends only the uncommitted remainder. An empty
remainder performs no request. Stable raw-prefix changes raise `ValueError`
without mutating the session; restart and replay rather than silently dropping
ASR revisions. A finalized session is idempotent for identical raw text.

`IncrementalResult`: `text`, `stable_text`, `heard`, `proposed_tail`,
`committed_chars`, `status`, `final`, `llm_calls`, `cost_usd`, `latency_ms`,
`request_latency_ms`, `provider`, `model`, `prompt_tokens`, `cached_tokens`.
Text fields are excluded from repr. Exceptions never include provider messages.
Oversized requests, malformed outputs and network failures retain heard text.
Fallback text is committed without retry so Stop never waits for a second call.
The timeout bounds a provider operation, not all possible ledger contention.

Optional `gate_fn(heard_tail, proposed_tail, frozen_ctx)` returns a string or an
object with `.text`; this adapts `proposal_gate.gate`. Rejected proposals remain
available in `proposed_tail`. Safety is not established by synthetic tests.

The first system message is identical throughout a session, with bounded,
copied prior context. Only a short read-only left context changes alongside the
new tail. Request content plus schema is capped at 7,000 UTF-8 bytes, with at
most 1,024 output tokens, comfortably below the 10k-token request constraint.

The reviewed lead shared-client updates are consumed through authorized main.
Sessions reuse one lazy `httpx.Client`; close the session after draining or use
the context manager. A caller-owned `http_client=` is reused and never closed
by this module. `StreamingCorrector` has the same close/context-manager API.
`IncrementalConfig(cache_prefix=True)` marks the frozen system content with an
OpenRouter cache breakpoint. Default implicit caching avoids explicit caching
minimum-size problems on short prompts. `provider="groq"` or
`provider="cerebras/fp16"` pins an endpoint without fallback; request pricing must
also fit the shared guard's verified endpoint cap.

[OpenRouter prompt caching documentation](https://openrouter.ai/docs/guides/best-practices/prompt-caching)
describes provider-dependent implicit caching and explicit breakpoints. A stable
prefix alone does not prove a cache hit; report returned cached-token metadata.

R data labels are pending silver until independent agreement. Sent T3 messages
are never references; genuine wrong counts require future user gold. Component
tail-correction timing is not Stop-to-editable E2E timing.

Run benchmarks in PowerShell with `PYTHONPATH=<worktree>\src` and
`CONTEXTVOICE_ENV=C:\Users\senni\contextvoice\.env`:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/latency_fast_benchmark.py --synthetic --limit 8 --output D:\contextvoice-data\runs\s3-v-fast\public-probe
& D:\contextvoice-data\venv\Scripts\python.exe scripts/latency_fast_benchmark.py --manifest D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl --limit 12 --models google/gemini-3.1-flash-lite --output D:\contextvoice-data\runs\s3-v-fast\real-dev
# Same parameters plus frozen dev policy and --split test in a fresh output directory.
```

`--baseline raw|post` keeps Handy transcription and post-processing distinct.
`--asr-records ... --input-arm ...` corrects saved ASR instead; dependency engine
families are retained for silver exclusion. `--references silver.jsonl` scores
only references whose provenance shows two independent families excluding both
the correction model family and input ASR family. Missing references remain
unscored rather than treating the app or sent messages as truth. These derived
corrections never vote in silver. U-eval can rescore records against fresh
leave-family-out references and future completed user gold without new calls.
Outputs retain `id/arm/engine_family/reference_exclude_families/text/status`.
Pass their `records.jsonl` paths to `scripts/eval_user_bakeoff_gold.py --records`.

The runner uses one timed clip at a time. It saves progressive results only
under D:, logs aggregate counts, balances English/Dutch/undetermined and
prior/no-prior-context strata, and requires a frozen dev policy on test. Language
flags come from the unchecked raw-app heuristic; the correction prompt preserves
Dutch/English code-switching. No English language is forced. Historical clips
without prior context get an empty context, with no future-thread fallback.
Artificial word-count chunk boundaries benchmark the correction component;
they do not simulate ASR stability, microphone timing or composer delivery.
Names split across already committed chunks may be unrecoverable. Keep the
streaming holdback enabled and evaluate the actual stream separately.

`scripts/latency_fast_stream.py --allow-cloud --output <new D: directory>`
replays four real dev clips at recording pace through unhinted auto-language
Whisper and this correction adapter. Whisper owns the GPU lock on its worker
thread. The script waits for each worker to drain before closing its warm client
or starting another engine. Cancellation/timeouts retain failures. It reports
Stop to returned text, excluding composer delivery and physical microphone.
Pre-recording disk read/resampling is reported separately. Acquire the agreed
exclusive GPU slot before running; never stop installed applications.

`scripts/latency_fast_cache.py --output <new D: directory>` probes caching using
a long public fixture; `prior_text_bytes=3500` makes the bounded prior prefix
large enough to exercise provider minimums while retaining the 7,000-byte cap.
This is separate from the default 1,200-byte prior-text policy. Actual returned
cached-token metadata is saved; no causal speedup claim follows from this probe.

Measured dev results (2026-10-14; component timing, no composer):

- Same 16 real-recording dev inputs from saved ElevenLabs Scribe v2: 10 English,
  4 Dutch, 2 undetermined by R's unchecked-app language heuristic; 9 with prior
  timestamp-associated context, 7 without. All models preserve language and see
  only the same saved ASR text plus genuine prior context where available.
- Flash Lite: batch p50/p95 **1.418/2.009 s**; final-tail **1.429/2.151 s**.
- GPT-OSS120B on Groq: batch **0.648/0.976 s**; final-tail **0.587/0.854 s**.
- GPT-OSS120B on Cerebras: batch **0.591/1.128 s**; final-tail **0.596/1.242 s**.
- Each model: 16 batch and 16 incremental outputs, **0 correction fallbacks**.
  Incremental means artificial 32-word boundaries: 25 requests per 16 clips;
  timing is not Stop-to-editable or measured streaming ASR scheduling. Batch
  changed 5/16, 4/16, 5/16 inputs respectively; incremental changed 6/16, 10/16,
  7/16. Changes are disagreements, not genuine errors or recoveries.
- Separate app-raw dev12 (4 English, 4 Dutch, 4 uncertain; 6 with prior context):
  Lite final-tail 1.348/1.946 s with 0/24 correction fallbacks; Flash 3/24
  fallbacks; Haiku 0/24. App text is an unchecked baseline, never a label.
- Public synthetic probe8: batch term recovery Lite9/9, Groq7/9, Cerebras8/9;
  incremental Lite9/9, Groq5/9, Cerebras7/9 (one Groq fallback). This small easy
  fixture exposes a speed/accuracy tradeoff; it does not establish real accuracy.
- Long public cache probe16 requests: 0 failures. Haiku/Azure returned 1,881
  cached tokens on each of three explicit-cache follow-ups (5,643 read tokens).
  Gemini reported 0 cached tokens. The short real prefixes had no Lite cache
  hits; pinned GPT-OSS providers also returned some implicit-cache reads.
- Earlier pinned Groq/Cerebras404s came from the shared catalog-price cap,
  **resolved by lead commit cbe35ac**. Both providers were reached successfully
  afterward with identical frozen public-dev request settings.
- Four initial cold GPU replay attempts failed before ASR/model-ready; zero
  ASR calls. All workers drained. Those failures are retained, with no successful
  delivered-text latency claimed. Warm bounded replay is a separate cohort.

Private outputs: `D:\contextvoice-data\runs\s3-v-fast\real-dev-01`,
`real-dev-elevenlabs-01`, `real-dev-groq-01`, `real-dev-cerebras-01`.
Each contains `records.jsonl`, aggregate `summary.json`, and saved policy/ids.
The correction family's conservative U-eval name is `google`, `openai`, or
`anthropic`; dependencies also exclude the upstream ASR family. Derived paths
never vote in silver. `status=ok` means usable delivered text, including heard
fallback; `fallback`/`correction_status` retain correction failures. Every call's
latency stays in component distributions, including fallback calls.

Offline independent rescoring (no new provider calls):

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/latency_fast_score.py --items D:\contextvoice-data\runs\s3-u-eval\items.jsonl --asr-records D:\contextvoice-data\runs\s3-u-eval\records.jsonl --corrections D:\contextvoice-data\runs\s3-v-fast\real-dev-elevenlabs-01\records.jsonl D:\contextvoice-data\runs\s3-v-fast\real-dev-groq-01\records.jsonl D:\contextvoice-data\runs\s3-v-fast\real-dev-cerebras-01\records.jsonl --output D:\contextvoice-data\runs\s3-v-fast\silver-dev
```

Uses the reviewed U-eval scorer, preserving source-family exclusion and scheduled
cohorts. Strict silver coverage and held-out results will be reported after
saved source outputs are available. Genuine wrong changes, user-gold accuracy,
physical mic and composer delivery remain unmeasured. No default promotion.
