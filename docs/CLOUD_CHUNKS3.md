# Experimental OpenRouter batch cloud chunks

`CloudChunkEngine` adapts OpenRouter word timestamps to the existing
`StreamingSession`. This is overlapping **batch cloud chunks**, not provider
realtime audio or WebSockets. No GPU/model construction is needed. Product owns
selectable UI integration; do not promote the default from this experiment.

```python
from contextvoice.asr.cloud_chunks import CloudChunkEngine
from contextvoice.app.streaming import StreamingSession, StreamingConfig

engine = CloudChunkEngine(allow_cloud=True, language=None)
session = StreamingSession(engine, config=StreamingConfig(chunk_s=3.0))
session.push(mono_float32_16khz_audio)
result = session.stop(timeout_s=45)
closed = session.wait_closed(timeout_s=25)
# Do not reuse engine until closed is True. Cancelled calls can still be billed.
```

Constructor keywords: `model="elevenlabs/scribe-v2"`, `allow_cloud=False`,
`language=None`, `http_client=None`, `timeout_s=20`, `max_audio_seconds=90`,
`max_tokens=1024`, `hints=False`, `hint_policy=None`, `max_keyterms=32`,
`missing_timestamps="provisional"`, `tag="s3-cloud-stream"`, `budget_usd=2.0`.
Budget is a cumulative tag ceiling, enforced by shared `llm.chat`. The $2 worker
ceiling cannot be raised through this constructor.

All paid requests use `contextvoice.llm.chat(endpoint="audio/transcriptions")`
with `response_format="verbose_json", timestamp_granularities=["word"]`.
The shared guard must include `ChatResult.audio_metadata` (main b0eabbb).
There are no direct provider calls. Audio is bounded PCM mono16k WAV. The
conservative 8500-token request policy is an estimate, not measured tokenization.
Language None omits the language hint; English is never forced by default.

`engine.session()` creates one owned HTTP client and closes it even after a
failure. StreamingSession enters it on its owner thread. Nested engine sessions
reuse that client. A supplied `http_client=httpx.Client(...)` stays caller-owned
and must be closed after all streams drain. The engine serializes its calls.

Words use actual provider timing, with finite, monotonic starts/ends inside the
audio duration. The normalized word list must cover the full returned text.
Missing timestamps remain provisional until Stop; `missing_timestamps="error"`
instead rejects them. If timestamps disappear after a prefix commit,
StreamingSession fails safely. No alignment is synthesized. Missing confidence
uses the existing WordHyp convention 1.0, **not** calibrated certainty; the
aggregate `confidence_provided_words` makes that distinction explicit.

Scribe hints are unsupported and omitted. Other models may use an explicit
reviewed `HintPolicy` through supported OpenRouter provider.options fields;
only bounded ranked terms are sent. No raw context snippets or app transcripts
are used as hint text here. Context must be strictly prior and is frozen by
StreamingSession. Failed responses raise fixed safe messages, without provider
response bodies. `last_metadata` contains aggregates only; transcript repr hides
private text and words. Do not print inherited Transcript/WordHyp objects.

Offline validation: 22 tests passed, including opt-in, transport, timing bounds,
full word coverage, missing timestamps, owned/caller HTTP lifetime, error privacy,
hint ranking, size refusal and actual StreamingSession protocol integration.

Initial real probe: 5 seconds from the copied DEV corpus, Scribe returned 16 valid
word timestamps; client wall 1365.6ms, HTTP 1172.4ms, encoding 0.72ms. One serial
request, automatic language detection, $0.00015278 recorded cost. This is batch
probe timing, not Stop-to-text, composer delivery, or accuracy evidence. Private
probe output is saved only under D:\contextvoice-data\runs\s3-cloud-stream.

Sources: [OpenRouter STT API](https://openrouter.ai/docs/api/api-reference/stt/create-transcription),
[Scribe catalog](https://openrouter.ai/elevenlabs/scribe-v2). Public models API
discovery saved under D:; Scribe, Microsoft MAI2 and OpenAI Whisper models appeared
as audio-to-transcription models. Catalog appearance does not prove timestamps
or hint support. Paced real replay results will be appended after measurement.
