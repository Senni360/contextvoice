# Sprint 2 LLM requests and DEV model comparison

Implementation lives on `w/s2-models`; no production model default is changed.
The first increment adds `llm.chat(..., response_schema=<raw object JSON Schema>,
schema_name="contextvoice_response", reasoning=<OpenRouter preferences>)`.
Schema requests use `response_format.type=json_schema`, `strict=true`, and
`provider.require_parameters=true`. Existing `json_mode=True` remains JSON-object
mode. Callers must validate responses locally; structured requests never authorize
arbitrary transcript edits. `temperature=None` omits unsupported temperature.

The production resolver keeps its string-returning API, requests a text-object
schema, and accepts only exact heard/candidate span strings. It preserves aligned
base separators and surrounding words; unsupported rewriting falls back. The
lexical controls resolver offers `structured=True` for a candidate-index schema
with exact slot count; it also checks each slot's own option range locally. Its
default stays legacy JSON mode so saved sprint-1 experiment callers remain usable.

## Cloud worker API

```python
result = contextvoice.llm.chat(
    [{"role": "user", "content": [
        {"type": "text", "text": "Transcribe this audio. Return JSON with text."},
        {"type": "input_audio", "input_audio": {"data": wav_base64, "format": "wav"}},
    ]}],
    "google/gemini-3.5-flash-lite", tag="YOUR_WORKER_TAG", budget_usd=YOUR_CAP,
    max_tokens=1024, response_schema={
        "type": "object", "properties": {"text": {"type": "string"}},
        "required": ["text"], "additionalProperties": False,
    }, reasoning={"effort": "minimal", "exclude": True},
)
```

Input audio must be valid inline base64 **PCM WAV** (mono/stereo, 8–192 kHz,
1–4 byte samples, up to 20 MB decoded total and one hour total per call).
Use PCM16, not a floating-point WAV subtype. Truncation, duplicate data chunks,
trailing bytes, compressed formats, remote URLs, image/video parts and unsupported
model audio tariffs are refused before paid dispatch. Text-only Ollama remains
supported and can receive a schema via its native `format` field.

WAV frame count supplies duration. [Google documents 32 audio tokens/second](https://ai.google.dev/gemini-api/docs/audio).
Reservations use 64 tokens/second plus 1,024 tokens per audio part, then the
existing 2x reservation margin. Text/schema framing is counted separately as
UTF-8 bytes; base64 audio is excluded. Public model and endpoint prices are cached
for one hour on D:. Audio routing is pinned to known Google endpoint tags with
fallback disabled because OpenRouter's text `max_price` filter has no audio cap.
The worst known pricing tier is reserved. Missing/invalid prices fail closed;
timeouts retain their reservation and missing billed cost settles to the reserved
amount. Paid calls remain serialized under the shared spend lock.
`length`, `content_filter` and generation-error completions are rejected after
cost settlement. `ChatResult.finish_reason` preserves successful finish metadata.

The client logs only accounting metadata and numeric usage fields, never raw
messages, audio, schemas or responses. Test keys are synthetic. No dependencies
were added. No T3 storage/app access, GPU jobs, config/types/pyproject edits.

## Catalog and comparison

[OpenRouter's actual public catalog](https://openrouter.ai/api/v1/models) was fetched
at **2026-10-13 14:10:31 UTC / 16:10:31 CEST** and saved under
`D:/contextvoice-data/runs/s2-models/catalog.json`. The selected current models are
`anthropic/claude-haiku-5.5`, `openai/gpt-6-luna`, and
`deepseek/deepseek-v4.1-flash`. Base prompt/output prices per million tokens are
respectively **$0.10/$0.50**, **$0.10/$0.50**, and **$0.0438/$0.1752**.
Haiku's long-context tier is $0.50/$2.50; Luna's is $0.20/$0.75. The guard uses
those maximum tiers even for short requests. Gemini 3.5 Flash Lite's catalog
text/audio/output rates are $0.30/$0.30/$2.50 per million tokens; endpoint rates
can differ and are checked separately. Prices are snapshots, not promises.

Run from this worktree with the shared Python and main `.env`:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/resolve_s2_models.py `
  --output D:\contextvoice-data\runs\s2-models\dev56
```

The fixed run uses clean synthetic **DEV56**, saved unhinted ASR, context-only
lexical slots, and byte-matched sprint-1 prompt data. It compares the three fresh
models with saved GPT-4.1 mini, Sonnet 4.5 and DeepSeek v3.2 outputs on the same
candidate inventories. No TEST rows are selected or tuned. Historical latency
is labeled original client latency; fresh latency is resolver-client latency,
excluding ASR/context construction, not end-to-end speech latency. One shared tag
has a cumulative **$3** cap across all runner invocations. Prompts and raw outputs
are saved only on D:. Results are in `dev56/summary.json`; comparison was still
running when this first increment was committed.
