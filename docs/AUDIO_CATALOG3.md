# Sprint 3 OpenRouter audio catalog

Discovery queries both `GET /api/v1/models` and
`GET /api/v1/models?output_modalities=transcription`. The default query omits
dedicated speech-to-text models; absence there is not provider absence.

`src/contextvoice/asr/audio_catalog.py` contains public metadata only. Its
`build_catalog(default_data, transcription_data, endpoint_data=None)` returns
`AudioModel` records. `fetch_catalog()` adds public endpoint tags/prices and
explicit endpoint-metadata failures. `save_catalog()` requires output on D:.
`scripts/asr_cloud_reachability.py` writes a small sanitized catalog and optionally
reuses U-direct's `OpenRouterTranscribeEngine`. It contains no paid HTTP transport.

From this worktree in PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_cloud_reachability.py
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/audio_catalog -q --basetemp D:\contextvoice-data\tmp\s3-u-azure-tests
```

Catalog: `D:\contextvoice-data\runs\s3-u-azure\audio-catalog.json`.
Probe an existing **public/synthetic**, finite mono16k WAV on D:, at most 60s:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_cloud_reachability.py --probe --audio D:\contextvoice-data\runs\s3-u-azure\fixture.wav --models elevenlabs/scribe-v2 microsoft/mai-transcribe-2 openai/gpt-transcribe google/gemini-3.5-transcribe google/gemini-3.1-flash-lite
```

Before integration, `--transport-worktree C:\Users\senni\contextvoice-wt\s3-u-direct`
allows a read-only import of U-direct's module; it does not copy/merge/edit that
branch. Shared `llm.chat` must support guarded STT for dedicated model probes.
The cumulative probe tag is `s3-u-azure`, capped at $1 in the shared ledger.
Each probe checkpoints the catalog on D:. `--resume --probe --audio <fixture>`
reuses that public snapshot and skips every previously attempted model.
No raw exceptions, transcripts or response strings enter the catalog or console.
Probes have hints disabled: reachability does not establish vocabulary-boost
effectiveness, accuracy, streaming audio input or Stop-to-editable latency.

## Endpoint and hint contract

Dedicated models with `transcription` output use `/api/v1/audio/transcriptions`,
returning top-level text and usage. General audio-input models use
`/api/v1/chat/completions` with base64 `input_audio` and text context.

Hints carry `status`, `mechanism`, `provider_tags`, `reason`, and documentation
`source`. `unverified` means no verified OpenRouter field, not a missing upstream
feature. Catalog context limits are model metadata; our requests cap text at
3000 characters, audio at60s and probe output at512 tokens, comfortably below
10k for supported Gemini accounting. Unknown accounting remains guarded/refused.

- MAI2: documented `provider.options.azure.phraseList.phrases` list.
- Whisper Large V3/Turbo: conditional `provider.options.groq.prompt`; only a
  matched Groq endpoint receives it. STT routing cannot be pinned with `only`.
- ElevenLabs Scribe: OpenRouter's STT allowlist omits keyterms; unlisted fields
  are ignored. Native Scribe keyterms must not be reported as supported here.
- Deepgram Nova3: documented forwarding allowlist excludes keyterm/keywords.
- AssemblyAI Universal3.5: its official OpenRouter integration documents
  `provider.options.assemblyai.keyterms_prompt`, `prompt`, and
  `conversation_context`; use `keyterms_prompt`, not speculative `keyterms`.
- Other STT hints remain unverified until their OpenRouter forwarding is checked.
- Top-level transcription `prompt` is ignored. A successful response proves
  neither forwarding nor effectiveness.

Every record retains raw prices and a separate `pricing_basis`. MAI2's `0.1`
and MAI1.5's `0.36` are **USD per audio hour**, not per token/second. GPT-4o
transcription variants and Gemini3.5 Transcribe are token-priced. Duration-priced
models use their model-page units. Unknown future models keep unknown units.
Catalog prices are not measured spend; settlement must use `usage.cost`.

No OpenRouter streaming-audio-input contract was established. Streaming model
names/native capabilities or streamed chat output do not establish that feature.
Scribe's native realtime WebSocket is outside this sprint's OpenRouter interface.

Language metadata records optional ISO-639-1 STT hints and the documented
autodetection interface when `language` is omitted. Only MAI2 code-switching is
explicitly verified here from its OpenRouter page. Dutch support/accuracy and
mixed-language accuracy remain unverified/unmeasured, separately from this
interface contract. Probes pass `language=None`. Downstream evaluation must
separate English, Dutch, mixed and uncertain clips, retaining both Handy raw and
post-processed baselines; English-forced Dutch errors cannot become term misses.
AssemblyAI is an exception: its official OpenRouter announcement says English
by default, conflicting with generic OpenRouter autodetection documentation.
The catalog records this conflict. Explicit language forwarding must be verified
before including its Dutch/mixed clips in accuracy scoring.

## Measurements

Public API snapshot on2026-10-14:462 default models,47 default audio-input
models,25 additional dedicated transcription models;72 combined records, zero
endpoint-metadata failures. All25 dedicated models had public provider endpoints.

Live pass completed18:40 CEST:72 catalog entries attempted,38 returned nonempty
text (**25/25 dedicated STT,13 general Gemini chat**), zero empty responses.
The34 failures separate into18 shared pricing/capability guard refusals,
two adapter validation refusals for dynamic aliases,12 batch-variant request
errors, and two60s timeouts (Gemini3.1 Pro Preview and Gemini3.8 Flash).
Guard/alias refusals establish no upstream provider absence/unreachability.
No retries. Failure kinds are sanitized; raw provider bodies are discarded.

The public fixture is5.9833125s mono16k PCM16, generated locally by Windows SAPI
from synthetic English text. Requests omit a language hint. Exactly one timed
clip ran concurrently. Per-model wall timing includes construction, validation,
encoding, guard, upload/HTTP and text return; it excludes composer delivery.
Separate HTTP timings appear in the D: catalog. For the initial core probes,
wall timings were Scribe1.289s, MAI2 1.975s, GPT Transcribe0.908s,
Gemini3.5 Transcribe3.201s, Gemini3.1 Lite16.274s. These are one observation
per model on one synthetic clip; no p50/p95 or real-voice latency claim.

Successful-response settled cost:$0.01751168. Ledger net including unresolved
timeout reservations:$0.11032148; pending reservations:$0.0928098. All are below
the cumulative$1 worker cap. These reservations are not measured charges.
Artifacts `audio-catalog.json` and `summary.json` under the output root contain
ids, endpoint/pricing/hint/language metadata and sanitized probe aggregates,
never transcript/audio/key values. No user's private recordings were read.

Offline validation:15 tests passed; no network/GPU/private recordings required.
Accuracy, hint effectiveness, Dutch/mixed accuracy, genuine wrong counts,
streaming audio input and Stop-to-editable text remain **not measured**.
No new dependencies or shared-file edits. Authorized lead commits81eff53 and
f26f270 were cherry-picked and reviewed main5808a74 merged by user instruction.
U-direct owns transport and MAI2 nested phrase-list support. Its policy needs
`keyterms_prompt` for documented AssemblyAI keyword forwarding. The shared
guard currently refuses non-Gemini chat audio; extending known audio tariffs
and token bounds is lead work, with no bypass from this worker.

## Official sources

- [OpenRouter speech-to-text interface/discovery/options](https://openrouter.ai/docs/guides/overview/multimodal/stt)
- [OpenRouter chat audio input](https://openrouter.ai/docs/guides/overview/multimodal/audio)
- [ElevenLabs OpenRouter forwarding allowlist](https://openrouter.ai/blog/announcements/elevenlabs-on-openrouter/)
- [MAI2 phrase-list fields and hourly pricing](https://openrouter.ai/microsoft/mai-transcribe-2)
- [MAI1.5 hourly pricing](https://openrouter.ai/microsoft/mai-transcribe-1.5)
- [GPT Transcribe duration pricing](https://openrouter.ai/openai/gpt-transcribe)
- [GPT-4o Transcribe token pricing](https://openrouter.ai/openai/gpt-4o-transcribe)
- [AssemblyAI OpenRouter hint contract and language default](https://www.assemblyai.com/blog/aai-on-openrouter)
- [OpenRouter STT collection with duration/token price units](https://openrouter.ai/collections/speech-to-text-models)

Labels remain silver multi-engine agreement until user review supplies gold.
T3 sent text supplies neither labels nor gold, and only strictly prior context
is eligible for downstream ASR hints. This discovery worker reads no app data.
