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
    "google/gemini-3.8-flash", tag="YOUR_WORKER_TAG", budget_usd=YOUR_CAP,
    max_tokens=1024, response_schema={
        "type": "object", "properties": {"text": {"type": "string"}},
        "required": ["text"], "additionalProperties": False,
    }, reasoning={"effort": "low", "exclude": True},
)
```

Input audio must be valid inline base64 **PCM WAV** (mono/stereo, 8–192 kHz,
1–4 byte samples, up to 20 MB decoded total and one hour total per call).
Use PCM16, not a floating-point WAV subtype. Truncation, duplicate data chunks,
trailing bytes, compressed formats, remote URLs, image/video parts and unsupported
model audio tariffs are refused before paid dispatch. Text-only Ollama remains
supported and can receive a schema via its native `format` field.
Gemini 3.8 has **mandatory reasoning**: `reasoning={"enabled": False}` is rejected
with HTTP 400. Use its catalog-supported `low` effort. `exclude=True` hides
reasoning but does not eliminate its cost or output-token consumption; increase
the output cap deliberately if `length` is rejected. The cloud owner's first
rejected audio attempts used the disabled setting; they are not ASR measurements.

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
can differ and are checked separately. Gemini 3.8 Flash's catalog
text/audio/output rates are $0.75/$0.75/$3.75 per million tokens.
Prices are snapshots, not promises.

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
are saved only on D:. Results are in `dev56/summary.json`.

## Completed measurements

All **56 rows/model** are scored, including 46 ordinary-language negatives and
10 positive target occurrences. Each model made 53 paid calls; three rows had
no candidate slots and cost nothing. Every fresh model has **10/10 targets and
zero false terms** against the same frozen 16-term project+garden inventory.
The raw-ASR baseline has 3/10 targets, zero FA and WER 25/387 = 6.46%.

| Model/request | WER errors/387 | Client p50/p95 ms (n=53) | Valid choice responses | Fresh cost |
|---|---:|---:|---:|---:|
| Haiku 5.5 / strict schema | 12 (3.10%) | 2053 / 13722 | 53/53 | $0.011773 |
| GPT-6 Luna / strict schema | 11 (2.84%) | 1323 / 1792 | 51/53 | $0.008252 |
| DeepSeek v4.1 Flash / strict schema | 14 (3.62%) | 1135 / 2257 | 53/53 | $0.003552 |
| GPT-4.1 mini / saved legacy JSON | 20 (5.17%) | 1163 / 1686, historical | 53/53 | Not a new call |
| DeepSeek v3.2 / saved legacy JSON | 21 (5.43%) | 1551 / 2682, historical | 53/53 | Not a new call |
| Sonnet 4.5 / saved legacy JSON | 25 (6.46%) | 7010 / 8034, historical | 2/53 | Not a new call |
| Sonnet 4.5 / fresh strict schema | 11 (2.84%) | 3829 / 17405 | 53/53 | $0.240162 |

The separate same-Sonnet diagnostic is under `sonnet-schema56/summary.json`:
the exact frozen prompts/candidates yield 53/53 valid outputs with a strict
schema, versus 2/53 in saved JSON mode. This supports the schema fix; model,
provider and time effects are not isolated by the old/new historical comparison.
Luna's two malformed outputs include prose after JSON and are rejected locally.
No fences are stripped or responses silently repaired. No model meets the client
p95 1.5-second target in this run; end-to-end latency and human quality remain
**unmeasured**. Do not promote DEV56 to a holdout or a human-speech result.

Total additional `s2-models` ledger spend, including both completed experiments:
**$0.2637383255**, with no unresolved reservation under this tag at closure.
No further paid calls were made by this worker. The modern-model run alone cost
$0.0235763255. At the Sonnet run's 14:33:00 UTC completion the global ledger
snapshot was $2.52023573994; other workers may change it.

Validation: **150 scoped offline tests passed** (LLM, resolver, shared core and
saved-model callers), with D: basetemp. Focused Ruff passes for the changed
client/resolver/runner/new tests. Two real decoder/resolver adapter tests pass.
One pre-existing app fixture at `tests/app/test_integrated_contracts.py:89`
expects an unoffered appended "now"; candidate-only validation intentionally
returns `"rename use state"`. The app-test owner/lead must update that expectation
or explicitly offer a candidate. That file was not edited by this worker.
