# OpenRouter audio/ASR catalogue (sprint 3, research memo M)

Source: `GET https://openrouter.ai/api/v1/models?output_modalities=transcription`
(25 STT models) plus `GET /api/v1/models` (audio-input chat models),
`GET /api/v1/models/<id>/endpoints` (provider slugs), OpenRouter STT/audio
docs, and provider docs. Fetched 2026-10-14 ~19:30 CEST. Prices are the
catalogue `prompt` field = **USD per audio-second** (spot-checked: whisper-1
$0.0001/s = $0.006/min matches OpenAI). `usage.cost` in each response is
authoritative — re-check at bake-off time.

Two transports exist. **(A) STT endpoint** `POST /api/v1/audio/transcriptions`
(unary: base64/URL/multipart in, JSON out; 60 s upstream timeout; NO streaming;
top-level params `language`, `temperature`, `response_format`,
`timestamp_granularities`; everything provider-specific goes under
`provider.options.<slug>` using that provider's own field names).
**(B) Chat endpoint** `/api/v1/chat/completions` with `input_audio` content —
any audio-input model below; biasing = free text prompt; `stream:true`
supported (SSE), but that streams the *text answer*, not partial transcripts.

## A. STT-endpoint models (the bake-off list)

| # | Model id | Provider slug (`provider.options.<slug>`) | Price $/s audio | ~$/10 s clip | Biasing on OpenRouter | Streaming | Dutch / code-switch | Latency notes |
|---|----------|-------------------------------------------|-----------------|--------------|----------------------|-----------|---------------------|---------------|
| 1 | `elevenlabs/scribe-v2` | `elevenlabs` | 0.0000306 | $0.00031 | Native keyterm prompting exists (batch ≤1000 terms, realtime ≤50). OR passthrough field **unconfirmed — test `provider.options.elevenlabs` at runtime** | No (unary). Native Scribe v2 Realtime (~150 ms, WS) is NOT exposed via OR | Dutch in "Excellent ≤5% WER" tier; 90+ langs; smart language detection | Batch chunks >8 min files ×4 internally |
| 2 | `elevenlabs/scribe-v2-medical` | `elevenlabs` | 0.0000306 | $0.00031 | Same as scribe-v2 | No | Same; fine-tuned clinical, same everyday accuracy (vendor claim) | Same |
| 3 | `deepgram/nova-3` | `deepgram` | 0.0000717 | $0.00072 | Native `keywords`/`keyterms` boosting. OR forwards allowlist (`punctuate`, `diarize`, `smart_format`, `detect_language` confirmed); **test `keyterms`/`keywords` under `provider.options.deepgram`** | No via OR | Multilingual incl. Dutch (verify on dev split) | Deepgram vendor claim: fast batch; measure |
| 4 | `openai/gpt-4o-transcribe` | `openai` | token-based: $0.0025/1M in, $0.01/1M out | ~$0.001–0.003/clip | Native `prompt`+`language` exist at OpenAI, but OR normalizes only `language`/`temperature`; multipart `prompt` is **accepted but ignored**; `verbose_json` **rejected**. For term biasing use chat path (B) instead | No (rejects verbose_json) | Multilingual incl. Dutch | Measure; token pricing varies with length |
| 5 | `openai/gpt-4o-mini-transcribe` | `openai` | token-based: $0.00125/1M in, $0.005/1M out | cheapest OpenAI | Same limits as gpt-4o-transcribe | No | Same | Cheapest+fastest OpenAI STT; prime speed candidate |
| 6 | `openai/whisper-large-v3` | `deepinfra/us`, `together`, `groq` | 0.0000075–0.0000308 | $0.00008–0.00031 | **`prompt` passthrough confirmed on `groq`** (OR docs example: `provider.options.groq.prompt`). Test on other two slugs | No | 99 langs incl. Dutch | Groq vendor claim: very fast inference; top speed pick for raw ASR |
| 7 | `openai/whisper-large-v3-turbo` | (check endpoints API) | 0.0000033 | $0.00003 | Same approach as v3 (test per slug) | No | Same | Turbo = distilled, faster; measure vs Groq v3 |
| 8 | `openai/whisper-1` | (check endpoints API) | 0.0001 | $0.001 | `prompt` ignored on OR (docs) — no biasing | No | Same | Baseline only |
| 9 | `openai/gpt-transcribe` | (check endpoints API) | 0.000075 | $0.00075 | Unknown — test | No | Unknown — test | New; include in bake-off |
| 10 | `microsoft/mai-transcribe-2` | `azure` | **0.1 (?!) — likely mis-scaled, verify via `usage.cost`** | **$1.00 if literal — DO NOT bulk-run before checking one call** | Diarization confirmed (`provider.options.azure.diarization.enabled`). Phrase-list/keyword support unknown — test | No; `verbose_json` rejected on 1.5, test on 2 | **#1 FLEURS multilingual (vendor), 60 langs, auto-ID + code-switching — best Dutch/EN-mix hope** | Measure |
| 11 | `microsoft/mai-transcribe-1.5` | `azure` | **0.36 (?!) — same warning** | — | Same as above | No (`verbose_json` rejected per OR docs) | Multilingual, verify | Same |
| 12 | `mistralai/voxtral-mini-transcribe` | `mistral` (+`mistral/eu`) | 0.00005 | $0.0005 | Native context biasing ≤100 terms (Mistral docs); OR field unconfirmed — **test `provider.options.mistral`** | No via OR (native Realtime sub-200 ms is direct-only) | 13 langs (verify Dutch on dev) | Mistral claim: noise-robust; measure |
| 13 | `mistralai/voxtral-small-24b-2507-stt` | `mistral` (verify) | 0.00005 | $0.0005 | Same test as above | No | Same | Larger model; accuracy-vs-mini arm |
| 14 | `mistralai/voxtral-mini-3b-2507` | `mistral` (verify) | 0.0000167 | $0.00017 | Same test | No | Same | Smallest/cheapest biasing test |
| 15 | `assemblyai/universal-3-5-pro` | `assemblyai` | 0.000125 | $0.00125 | Native `word_boost` list exists at AssemblyAI — **test `provider.options.assemblyai`** | No | Verify Dutch | Vendor claim: strong kickers on proper nouns; measure |
| 16 | `google/gemini-3.5-transcribe` | (check endpoints API) | token-based $0.002/1M in | ~$0.001/clip | Only `language` at top level; for keyterms use chat path (B) with Gemini audio input | No | Gemini multilingual incl. Dutch + code-switch (verify) | Prime speed/accuracy candidate |
| 17 | `google/chirp-3` | (check endpoints API) | 0.0002667 | $0.00267 | Native speech-adaptation phrase sets exist at Google — **test passthrough** | No | 100+ langs (verify) | Google enterprise ASR; measure |
| 18 | `nvidia/parakeet-tdt-0.6b-v3` | (check endpoints API) | 0.000025 | $0.00025 | Word-boosting is a local-Parakeet technique (sprint 2: no gain); OR field unknown — test | No via OR (model is streaming-designed) | Verify (EN-strong historically) | Fastconformer-class speed; measure |
| 19 | `nvidia/nemotron-3.5-asr-streaming-multilingual-0.6b` | (check endpoints API) | 0.0000033 | $0.00003 | Unknown — test | **Streaming-designed model, but OR exposes it unary** | "Multilingual" in name — verify Dutch | Cheapest; latency dark horse |
| 20 | `qwen/qwen3-asr-1.7b` / `qwen/qwen3-asr-0.6b` | (check endpoints API) | 0.0000075 / 0.0000033 | $0.00008/$0.00003 | Unknown — test | No | Likely EN/ZH-strong; verify Dutch (may fail → still useful as negative) | Cheap; measure |
| 21 | `x-ai/grok-stt-1.0` | (check endpoints API) | 0.0000278 | $0.00028 | Unknown — test | No | Unknown — test | Include for coverage |
| 22 | `meta/muse-voice-transcribe-1.0` | (check endpoints API) | 0.00005 | $0.0005 | Unknown — test | No | Unknown — test | Include for coverage |
| 23 | `fish-audio/transcribe-1` / `transcribe-1-pro` | (check endpoints API) | 0.0001 both | $0.001 | Unknown — test | No | Unknown — test | Include for coverage |
| 24 | `openai/gpt-audio*` via STT | — | — | — | Not STT models; use chat path (B) | — | — | — |

Absent from OpenRouter (report honestly): **Soniox, Speechmatics, Gladia,
Azure Speech direct, Rev.ai** — no slugs in `/models` (462 models) or the
STT list. Sprint-3 T-phase references to "Azure phrase lists" must target
`microsoft/mai-transcribe-*` via `provider.options.azure` (unconfirmed) or be
dropped.

## B. Audio-input chat models (transcribe-by-prompting; biasing = prompt text)

Full prompt control: paste ranked keyterms + T3 context + "transcribe
verbatim, prefer these spellings" into the text part. `stream:true` gives
incremental text (not word timestamps).

| Model id | Audio price | Notes for dictation |
|----------|-------------|---------------------|
| `google/gemini-3.1-flash-lite` | $0.0000005/tok audio (~$0.50/1M) | Sprint-2 measured: HTTP p50 1.3 s. Default speed pick |
| `google/gemini-2.5-flash-lite` | $0.0000003/tok | Even cheaper; echo/keyword regressions seen in sprint 2 — keep as negative control |
| `google/gemini-3.8-flash` / `3.5-flash` / `3.1-pro-preview` / `4-argon` | $0.00000075–0.000002/tok | Accuracy ladder arm |
| `mistralai/voxtral-small-24b-2507` | $0.0001/tok audio (= pricey per audio token — watch `usage.cost`) | Transcription-specialized chat model; prompt-bias arm |
| `openai/gpt-audio` / `gpt-audio-mini` | $0.000032 / $0.0000006 per audio token | OpenAI audio understanding; mini is cheap |
| `qwen/qwen3.8-omni-flash`, `xiaomi/mimo-v2.6-flash`, `thinkingmachines/inkling-small`, `meta/muse-wonder`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `perceptron/perceptron-mk1.5` | various (see `/models`) | Coverage arms; Dutch likelihood low except Qwen/MiMo (verify) |

## Recommended bake-off shortlist (for U workers)

1. **Speed tier:** `whisper-large-v3-turbo` (groq), `gpt-4o-mini-transcribe`,
   `nemotron-3.5-asr-streaming`, `gemini-3.1-flash-lite` (chat path).
2. **Biasing tier:** `scribe-v2` (keyterms), `nova-3` (keyterms),
   `voxtral-mini-transcribe` (100 terms), `universal-3-5-pro` (word_boost),
   `whisper-large-v3` via groq `prompt`, plus chat-path Gemini with keyterm prompt.
3. **Dutch/code-switch tier:** `mai-transcribe-2` (ONE probe call first —
   confirm price via `usage.cost`), `scribe-v2` (`language:"nl"` vs auto),
   `chirp-3`, `gpt-4o-transcribe`.
4. Always run `language` unset (auto) AND explicit (`en`, `nl`) arms on
   Dutch/mixed clips — English-forced errors don't count as misses (sprint brief).

## Metering/latency protocol

Per-clip wall clock Stop/upload → returned text, p50/p95, ≤3 concurrent;
`usage.seconds` + `usage.cost` logged per call; composer delivery reported
separately. Upstream 60 s timeout → split >~1 min clips; prefer mp3/opus
uploads (25 MB multipart cap; larger via base64 JSON on OpenAI/Groq slugs).
