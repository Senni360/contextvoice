# Lazy opt-in generative resolver API

Lead-facing module: `contextvoice.resolve.generative`. No script imports or ASR
model allocation. No audio transmission: this is a guarded text LLM resolver.

```python
from contextvoice.resolve.generative import resolve_generative

result = resolve_generative(
    audio,               # actual mono floating-point 16 kHz array, or None
    raw,                 # original Transcript, not generated text in raw's place
    ctx,                 # actual pre-recording ContextBundle, or None
    model,               # e.g. openai/gpt-6.1-sol
    allow_cloud=True,     # required; a key does not imply authorization
    asr_owner=engine,     # optional; never loaded, borrowed, or retained here
    alternatives=None,   # None: actual raw.nbest; (): do not include alternatives
    acoustic_proposals=None,  # optional already-computed, original-offset scores
    mode="full",         # or experimental "spans"
    tag="s2-x-wildcard",
    budget_usd=3.5,       # cumulative research-tag cap, including previous calls
)
text = result.text
```

The root owns shared pipeline/CLI wiring and can pass actual audio/raw/owner to
this function. Existing `(rich,ctx,model)` callbacks can instead construct
`make_resolver(allow_cloud=True, model=model, tag=..., budget_usd=...)`; its
`last_result` contains metadata and `__call__(rich,ctx,model=None)` returns text.

`GenerativeResult` exposes `text`, `heard`, `status`, `llm_calls`, `cost_usd`,
`latency_ms` (fresh resolver client incl context/window preparation),
`request_latency_ms` (HTTP request incl network, not intrinsic model time),
`provider`, `service_tier`, actual returned `model`, `audio_supplied`,
`asr_engine`, `alternative_count`, and optional character `windows`.
Unavailable provider/timing fields remain None; there is no invented confidence,
word timing, n-best score, or ASR latency. Raw transcript remains unchanged.

The owner must compute genuine alternatives and release CUDA admission before
the call. An active CUDA owner's session produces `fallback:gpu_session_active`
without dispatch. The resolver never transcribes audio again or fabricates text
variants. Alternatives accept actual `Transcript` outputs from another engine
or `ASRAlternative(text, engine, score=None)`. Scores are optional, uncalibrated
decoder scores. None consumes only actually populated `raw.nbest`; the public
Whisper engine normally supplies an empty list. The best measured policy is
single-hypothesis full Sol; adding alternatives is a separate experimental option.

The root's planned `--acoustic-verify` AFTER generation should call the existing
frozen acoustic stage with `local_text=result.text`. Unsupported generated edits
keep generated text. Acoustic evidence BEFORE generation is accepted through
`acoustic_proposals`, but its DEV accuracy regressed; do not make it the default.
Acoustic candidate dictionaries are allowlisted to original offsets/heard text,
candidate spelling, compatibility, and mean acoustic delta. Cached references,
targets, rewrites, source labels and diagnostic fields cannot enter the prompt.

Malformed responses, transport errors and invalid inputs preserve heard text
with safe categorical status. No retry. Empty heard input skips dispatch. Call
failure may still leave a conservative ledger reservation; the shared client is
the accounting authority. Normal caller budget/tag can be supplied for app use.
Only the research experiment uses the authorized cumulative $3.5 tag.
