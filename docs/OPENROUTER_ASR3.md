# OpenRouter batch ASR transport (sprint 3)

Owner: `s3-u-direct` (historical name; no direct-provider adapters).
All requests use `contextvoice.llm.chat` and its shared global/tag spend guard.
Only `OPENROUTER_API_KEY` from the existing environment is needed.
Nothing sends on import or construction; `allow_cloud=True` is required.

```python
from contextvoice.asr.openrouter_transcribe import OpenRouterTranscribeEngine

engine = OpenRouterTranscribeEngine(
    model="elevenlabs/scribe-v2", allow_cloud=True,
    endpoint="audio/transcriptions", tag="s3-u-eval", budget_usd=7,
)
result = engine.transcribe(mono_float32_16k, strictly_prior_context)
text = result.text                 # private: save under D:, never log
aggregate = result.metadata       # numeric/capability metadata; no private text
```

`OpenRouterTranscript` extends `Transcript` with `metadata`. Word hypotheses are
empty: this adapter does not invent timestamps or confidence. `last_usage`,
`last_cost_usd`, `last_request_latency_ms`, `last_provider`, `last_service_tier`
and `last_metadata` are available for evaluation. They reset before each call.
Latency includes local validation/encoding, shared guard and request time;
`request_latency_ms` is the shared client's network timing when provided.
Metadata also separates `encoding_ms` (WAV/base64), `local_preparation_ms`,
`shared_call_wall_ms`, and `client_wall_ms`. Total includes encoding/upload/HTTP;
it does not include audio capture or consumer UI insertion. Time at most three
concurrent clips in the evaluation runner; these transport probes were serial.
Neither measures Stop → editable text. Streaming audio input is unsupported here.
There are no implicit retries, which could duplicate charges.

Constructor kwargs: `model` (required), `allow_cloud=False`, `endpoint="auto"`,
`language="en"`, `max_keyterms=32`, `max_context_chars=3000`,
`max_audio_seconds=120`, `tag="s3-u-direct"`, `budget_usd=1`, `timeout_s=60`,
`max_tokens=2048`, `hints=True`, `hint_policy=None`, `catalog_entry=None`,
`http_client=None`. Pass a caller-owned `httpx.Client` to reuse connections;
the caller closes it. `language=None` omits the language hint on both endpoints
and allows automatic language detection. Evaluation must use this for Dutch or
mixed recordings, and report English/Dutch/mixed strata separately. English-forced
Dutch failures must not be scored as terminology misses.
Audio must be finite mono floating point at 16 kHz. Empty input makes no request.
PCM saturates instead of wrapping. Inputs beyond the duration or request-size
policy fail before dispatch, without silent truncation.

`auto` reads `catalog_entry.architecture.output_modalities`: `transcription`
uses STT; audio input + text output uses chat. The catalog entry must match the
model. Without a catalog entry, conversational Gemini uses chat; IDs containing
`-transcribe` and other model IDs use STT.
Unknown/unsupported pricing is still refused by the shared guard. Explicit
endpoint selection is preferable when using discovery's `AudioModel.endpoint`.
Non-Gemini chat audio is blocked by the current shared guard until its tariff
and token bound have been verified by the lead.

## Shared endpoint extension

Lead owns `llm.py`. Required API, agreed in coordination `lead-llm-api.json`:

```python
llm.chat(messages, model, tag=tag, budget_usd=cap,
         endpoint="audio/transcriptions",
         transcription_options={"language": "en", "response_format": "json"})
```

One user message contains one base64 PCM WAV `input_audio` part. The shared
client extracts it for the dedicated endpoint, uses filtered STT catalog pricing,
reserves before dispatch, settles `usage.cost`, and returns `ChatResult`.
The adapter fails safely with `OpenRouterUnavailable` when the extension is
missing. It never bypasses the guard or calls another provider directly.
Provider errors are reduced to safe classes/status codes; response bodies and
original exception messages are not exposed. Budget errors retain their type
with a sanitized message. Partial/filtered/length-limited output is discarded.

## Supported context, with explicit limitations

Chat sends ranked deduplicated terms and a bounded prior summary as untrusted
spelling guidance. Raw snippets and term source metadata are omitted. Upstream
callers are responsible for passing strictly preceding context; sent T3 text is
unchecked context, never gold. The adapter never generates labels.

STT sends no context by default. OpenRouter **ignores top-level `prompt`**.
Its documented passthrough is `provider.options.<endpoint-tag>.<field>`.
Discovery can supply `HintPolicy(provider_tag, field, source_url, max_terms=32)`;
`prompt` (ranked vocabulary plus summary), `keyterms` (ranked list), and
`phraseList.phrases` (nested phrase list for MAI2) are supported.
The source must document that provider's field and OpenRouter
forwarding. Do not infer hint support from an HTTP success: integrations can
silently discard fields. ElevenLabs upstream keyterms do not establish that
OpenRouter forwards them. MAI2 supports the documented Azure nested phrase-list
shape; MAI1.5 is not assumed equivalent. No blanket provider hint claim.
`hints_sent` records delivery intent, **not measured effect** or provider use.
`hint_effectiveness_measured` stays false. Unsupported STT hints are explicit.

The adapter applies a conservative size policy: `64 * audio_seconds + UTF-8
prompt bytes + max_tokens + 512 <= 8500`. This is a refusal heuristic, not a
measured tokenizer count. Audio base64 is not counted as text. Long recordings
can require splitting even below 120 seconds. It uses PCM WAV only.

## Commands

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\s3-u-direct\src'
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/asr_openrouter -q --basetemp D:\contextvoice-data\tmp\s3-u-direct-check
# One 0.5-second synthetic silence reachability call, not an accuracy test:
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_openrouter_probe.py --allow-cloud --model elevenlabs/scribe-v2 --output D:\contextvoice-data\runs\s3-u-direct\scribe-probe.json
```

Use `--audio D:\contextvoice-data\...\copied.wav` for copied/public audio.
The probe defaults to language autodetection; `--language en` is explicit.
Output and input paths must stay under `D:\contextvoice-data`; stdout is
aggregate-only. The saved JSON contains private text when using private audio.

## Validation and evidence

Initial offline validation: 32 tests passed, no network/GPU. Follow-up tests add
language autodetection, MAI nested phrase lists, warm client lifetime and shared
safe exception vocabulary. They check guarded
dispatch, PCM saturation, context bounds, unsupported hints, nested options,
explicit opt-in, empty/invalid/oversized input, exception sanitization and partial
output rejection. No new dependencies or worker edits to shared files. The user
explicitly authorized cherry-picking the lead's shared STT/warm-client commits
`81eff53` and `f26f270`; those are dependency commits, not worker-authored changes.
Discovery belongs to U-azure; corpus silver
evaluation and future gold rescore belong to U-eval. Accuracy, genuine wrong
changes and Stop latency are not measured by transport unit tests.

Synthetic public speech probe, one 3.369-second Windows SAPI utterance, serial
calls on 2026-10-14 (English, no private recordings inspected):

- Scribe v2: total client 1821 ms; HTTP 972 ms.
- MAI2: total client 4214 ms; keyword phrase-list arm 5507 ms.
- OpenAI GPT Transcribe: total client 1112 ms.
- Gemini 3.5 Transcribe: total client 8830 ms; language autodetection.

These are one-call reachability timings, not distributions, comparative accuracy
or Stop → editable latency. Five successful paid requests cost about $0.000893.
Two initial Gemini attempts were refused before dispatch: the old heuristic
mistook its dedicated STT ID for conversational Gemini. The fallback now routes
`-transcribe` IDs to STT, with regression coverage. Explicit catalog endpoints
remain preferred. MAI phrase-list request success does not establish hint effect.
Saved outputs are under `D:\contextvoice-data\runs\s3-u-direct`.

Official sources checked 2026-10-14:

- [STT API and provider option rules](https://openrouter.ai/docs/guides/overview/multimodal/stt)
- [Transcription request schema](https://openrouter.ai/docs/api/api-reference/stt/create-transcription)
- [Chat audio interface](https://openrouter.ai/docs/guides/overview/multimodal/audio)
- [MAI2 phrase-list option and hourly price](https://openrouter.ai/microsoft/mai-transcribe-2)
