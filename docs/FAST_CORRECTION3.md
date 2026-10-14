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
session = IncrementalResolver(ctx, allow_cloud=True,
    config=IncrementalConfig(model="google/gemini-3.1-flash-lite"))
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

Provider caching is **not yet claimed**. The shared `llm.chat` transport currently
rejects `cache_control`, lacks provider preferences and uses `httpx.post` rather
than a persistent client. Lead requests are recorded in the worker contract.
[OpenRouter prompt caching documentation](https://openrouter.ai/docs/guides/best-practices/prompt-caching)
describes provider-dependent implicit caching and explicit breakpoints. A stable
prefix alone does not prove a cache hit; report returned cached-token metadata.

R data labels are pending silver until independent agreement. Sent T3 messages
are never references; genuine wrong counts require future user gold. Component
tail-correction timing is not Stop-to-editable E2E timing. Measurements pending.
