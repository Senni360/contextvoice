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
