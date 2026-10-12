# Application alpha

The application assembles the independently built engines. It provides a file CLI,
a local FastAPI API, and a Windows hold-to-talk client. No GUI is needed. Model
imports and microphone/clipboard dependencies are lazy. Importing the app or asking
for CLI help does not download a model or make a network call.

## Run on Windows

Always select this checkout's source with `PYTHONPATH`; the editable installation
in the shared environment points at the lead checkout.

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\app-polish\src'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $python -m contextvoice.cli transcribe audio.wav --repo .
& $python -m contextvoice.cli transcribe audio.wav --repo . --output annotated
& $python -m contextvoice.cli transcribe audio.wav --repo . --output json
```

The installed entry point is also `contextvoice transcribe audio.wav --repo .`.
`--output-file result.json` writes UTF-8. Warnings go to stderr, keeping stdout
valid JSON. `--markdown PLAN.md` is repeatable; `--chat chat.json` adds a chat export.

The default is local Whisper with **ASR hints off**, no phoneme model, automatic fusion when available,
no decoder, and no resolver. ASR is required: an unmerged ASR component produces an
actionable error instead of a fabricated transcript. If the context collector or
automatic fusion is missing, transcription continues with a visible warning.
An explicitly selected optional component must be available.

Repository/markdown/chat context is still collected and cached for fusion,
annotations, and explicitly selected decoding/resolution. Only the context passed
to ASR changes: `engine.transcribe(audio, None)` by default. `--asr-hints` opts
into passing the bundle to a supporting engine; `--no-asr-hints` explicitly disables
it. Parakeet declares `supports_context=False`, so it receives `None` even with
the opt-in and the pipeline reports an unsupported-hints warning. Default Parakeet
use produces no context/hotword warning. Custom engines can declare
`supports_context` or accept the shared `ctx` parameter.

This default follows the measured tiny.en CPU controls in `docs/CONTROLS.md`:
project hotwords recognized 21/25 positive terms but inserted project terms in
38/100 negatives; no hints recognized 3/25 positives with 0/100 negative insertions.
Those are synthetic tiny-model results, not a measurement of turbo, Parakeet,
fusion, or human dictation.

Built-in fusion uses `--fusion-mode conservative` by default. With the fusion
policy update merged, ambiguous “use state” and “click house” keep the heard
reading first and offer identifiers as annotations. `--fusion-mode identifier_dictation`
explicitly selects that owner's identifier policy. It requires a `FusionConfig`
with a `mode` field; an older fusion checkout reports an actionable error for
that explicit selection. Custom fusion functions retain their own policy.

```powershell
& $python -m contextvoice.cli transcribe audio.wav --repo . `
  --asr parakeet --phonetic wav2vec2 --fusion phonetic --output annotated
& $python -m contextvoice.cli transcribe audio.wav --repo . `
  --decoder rescore --resolver llm --model ollama/qwen2.5:3b
```

Explicit controls: `--asr whisper|parakeet`, `--phonetic none|wav2vec2`,
`--fusion none|auto|phonetic`, `--decoder none|rescore|decode`,
`--resolver none|llm`, and `--device auto|cpu|cuda`. `--phonetics` aliases
`--phonetic`; `--format` aliases `--output`.

LLM stages default to free local Ollama. Selecting an OpenRouter model requires
`--allow-cloud` / `PipelineOptions(allow_cloud=True)` before any engine is loaded.
That opt-in permits sending transcript and context to the selected provider. All
production model calls go through shared `contextvoice.llm.chat`; the built-in
decoder adapters use the assigned `app` ledger tag. This worker makes no paid calls.
Cloud spend remains subject to the shared client guard and the user's budget.

Secrets load through shared config from the main checkout's `.env`. Do not put
keys in command arguments. Model downloads/caches belong on D: through shared
config. GPU and local LLM stages use `util.gpu_lock`. Explicit CPU pipelines
without LLM stages avoid that lock. All device values, including `auto`, reach
engine constructors; ASR owns effective-device resolution. Use explicit CPU
until the ASR owner's auto fixes are merged.

## Local HTTP API

```powershell
& $python -m contextvoice.cli serve --port 8765 --asr whisper
curl.exe http://127.0.0.1:8765/health
curl.exe -H 'Content-Type: audio/wav' --data-binary '@audio.wav' `
  'http://127.0.0.1:8765/transcribe?repo=.&output=json'
```

`create_app(pipeline=...)` accepts an injected pipeline for offline tests.
`GET /health` reports configured engines, local-only policy, and busy state; it
does not claim that configured model dependencies are installed. `POST /transcribe`
takes raw WAV/FLAC bytes, `repo`, repeated `markdown`, `chat`, and `output` query
parameters. `refresh_context=true` forces recollection. `POST /context/refresh`
accepts the same context inputs and precollects without audio, returning status
and term count. Output defaults to JSON; plain and annotated return UTF-8 text.
There is no multipart dependency and no audio file is written to disk.

The default listener is `127.0.0.1:8765`. Requests with a browser `Origin` are
rejected. Set `CONTEXTVOICE_API_TOKEN` to require `Authorization: Bearer <token>`.
Binding to other hosts requires both `--allow-remote` and that token. This is a
native local alpha API, not a browser app or a public internet deployment.

Limits: 32 MiB encoded audio and 60 seconds decoded audio by default; use
`--max-seconds` to change duration. Duration is checked before decoding all samples.
Only one HTTP recording is admitted at a time; concurrent requests receive 409.
Invalid audio/output receives 422, excessive encoded size 413, unavailable
components 503, and unexpected engine/provider errors a generic 500. Raw provider
exceptions are not echoed because they may contain credentials or context.
Engine choices and cloud permission are fixed by the server, not request data.
ASR hints and fusion mode are also server-owned: use
`create_app(options=PipelineOptions(asr_hints=True))` or `serve --asr-hints` to
opt in. `/health` includes `engines.asr_hints` and `engines.fusion_mode`.
The JSON result's `stage_status.asr_hints` reports `disabled`, `enabled`, or
`unsupported`. Request query parameters cannot override the hint policy.

## Windows push-to-talk

```powershell
& $python -m contextvoice.cli desktop --repo .
# Recommended for a coding agent: preserve alternatives in the delivered text.
& $python -m contextvoice.cli desktop --repo . --output annotated
& $python -m contextvoice.cli desktop --repo . --output annotated --include-system-note
& $python -m contextvoice.cli desktop --repo . --paste
# Reuse the configured server:
& $python -m contextvoice.cli desktop --server-url http://127.0.0.1:8765 --repo . --paste
```

Hold Ctrl+Alt+Space, speak, and release any chord key to stop. Transcription runs
off the keyboard listener thread. Results print in the terminal. `--paste` opts
into writing the transcript to the clipboard and pressing Ctrl+V. It does not press
Enter. Paste happens only if the original foreground window AND focused control
are still active and all tracked keys have been released. A changed/unavailable
focus or held key skips paste; the transcript still prints. Clipboard contents
become the delivered transcript. No recording is saved. Ctrl+C stops the listener,
cancels a live recording, and prevents delivery from an in-flight transcription.

Use `--hotkey '<ctrl>+<alt>+<space>'`, `--input-device <name-or-index>`, and
`--max-seconds 30`. The duration cap stops recording automatically. Microphone
overflows discard the recording. Repeated presses while recording/transcribing
are ignored. The default desktop mode accesses neither clipboard nor focus APIs.

The server client allows loopback URLs by default; sending audio to a remote URL
requires `--allow-remote`. Bearer tokens come from `CONTEXTVOICE_API_TOKEN` (or
`--token-env OTHER_VAR`). HTTP redirects are disabled.

Desktop `--output plain|annotated` defaults to plain, preserving existing behavior.
Annotated output is recommended for a coding agent because it keeps uncertainty
visible. `--include-system-note` requires annotated output and prefixes exactly
`contextvoice.resolve.RICH_SYSTEM_NOTE`, the format interpretation note. It does
not add the resolver's instruction to reconstruct a request or call an LLM.
The same selected text prints and, only with `--paste`, reaches the clipboard.
The remote client requests the selected text format; for a JSON response it
selects `text` (falling back to `plain`) or `annotated` without losing alternatives.
The server's ASR/fusion/cloud settings remain authoritative for remote desktop use.

## Runtime inventory

```powershell
& $python -m contextvoice.cli doctor --metadata-only
& $python -m contextvoice.cli doctor --json --metadata-only
# Equivalent standalone entry point after the runtime-doctor branch is merged:
& $python -m contextvoice.doctor --json --metadata-only
```

The CLI lazily delegates to the separately owned doctor's `main(argv)`; it does
not load the app pipeline. `--metadata-only` skips torch/ORT imports. Inventory
does not prove model readiness. If that module is absent, the command reports
that the runtime-doctor branch must be integrated. See `docs/RUNTIME.md` when
available for installation and asset instructions.

## Injection and dependency contracts

```python
from contextvoice.app import Pipeline
from contextvoice.types import Transcript

class OfflineEngine:
    def transcribe(self, audio, ctx=None):
        return Transcript(text="rename useState", engine="fixture")

pipeline = Pipeline(OfflineEngine(), use_gpu_lock=False)
result = pipeline.transcribe(samples, sample_rate=16000, ctx=context)
print(result.text)
```

The pipeline uses shared `types.as_mono16k`, supplies contiguous mono float32
16 kHz samples, and validates shared return types. Application arrays use
`(frames, channels)` for stereo. Injectable stages:

| Stage | Contract | Lazy built-in targets |
|---|---|---|
| ASR | `Engine().transcribe(audio, ctx) -> Transcript` | `asr.WhisperEngine`, `asr.ParakeetEngine`; corresponding `whisper`/`parakeet` submodules |
| Phonetics | `Engine().recognize(audio) -> PhoneSeq` | `phonetics.PhonemeEngine`, `phonetics.engine.PhonemeEngine` |
| Context | `collect(repo, markdown, chat) -> ContextBundle` | `context.collect`, `context.collect:collect` |
| Fusion | `fuse(transcript, phones, ctx) -> RichTranscript` | `fusion.fuse`, `fusion.matcher.fuse` |
| Rescore | `NBestRescorer(model, chat_fn).rescore(transcript, ctx) -> RescoreResult` | `decoder.NBestRescorer`, `decoder.rescore.NBestRescorer` |
| Decode | `ConstrainedSpanDecoder(model, chat_fn).decode(rich, ctx) -> SpanDecodeResult` (or `.transcribe(transcript, phones, ctx)` without ambiguous fused spans) | `decoder.ConstrainedSpanDecoder`, `decoder.spans.ConstrainedSpanDecoder` |
| Resolver | `resolve(rich, ctx, model) -> str` | `resolve.resolve`, `resolve.resolver.resolve` |

Names above are under `contextvoice`. Built-in constructors use their default
model settings; `--device`, including auto, is passed when supported. Unknown required
arguments produce an actionable contract error before invoking the component.

Custom CLI stages accept `module:attribute`; ASR/phonetics attributes are engine
constructors and other attributes are functions. Custom decoder functions may
declare `rich`, `transcript`, `phones`, `ctx`, `audio`, and `model`; the adapter passes
only supported named parameters. Span functions receive the incoming rich object
as both `rich` and `transcript`; `asr_transcript` provides its base ASR. Functions
doing n-best rescoring should declare `phase="before_fusion"` to receive a
`Transcript` before fusion. Both public `contextvoice.decoder:decode` and
`:rescore` (also their `decoder.api` paths) have explicit adapters: decode gets
rich, rescore gets base ASR, and arbitrary pipeline metadata is never forwarded
to their `**options`. They return `RichTranscript`, `Transcript`, or
`str`. LLM functions loaded from a module must explicitly accept `model` to avoid
an implicit cloud default. Injected callables are trusted code; keep their model
calls behind the shared chat client. Remote API requests cannot select import paths.

N-best rescoring runs before fusion. Span decoding runs after fusion; when there
are no ambiguous fused spans, the decoder builds its own uncertain spans. Reports
are unwrapped and statuses retained in `stage_status`; decoder fallback statuses
also produce warnings. With fusion disabled/unavailable, one span preserves the
base text's punctuation and internal whitespace.

`PipelineResult` exposes `rich`, `context`, `resolved`, `text`, `timings_ms`,
`warnings`, `stage_status`, `.format('plain'|'annotated'|'json')`, and `.to_dict()`.
JSON schema version 1 includes selected `text`, rich `plain` and `annotated`,
`resolved`, shared dataclass `rich`/`context`, timings, warnings, and stage status.
Plain output uses resolved text if requested; annotated always preserves rich
ambiguity. Timings are wall-clock milliseconds; total includes GPU lock wait.

`Pipeline` is synchronous; serialize its callers. HTTP and desktop already do
this with `PipelineWorker`, one dedicated thread for lazy construction,
transcription, context refresh and clean shutdown. Accepted work drains before
assembled engines close on that same thread; injected engines remain caller-owned.
CPU backends cache naturally. The worker never opens an engine `session()` across
requests, so GPU backends keep their per-call release policy and no idle GPU
session blocks other sprint experiments. GPU lifetime is tested with fakes only.

Context uses a process-local four-entry LRU cache, default maximum age 30 seconds
(`--context-max-age`; 0 disables reuse). Keys include collector, repository and
explicit file paths. Explicit-file stat changes and Git HEAD/ref/index/root
changes invalidate immediately. Nested unstaged or stat-preserving edits expire
within the age bound; cache hits do not recursively scan. Returned bundles are
deep copies. Desktop precollects before listening; expired clips recollect.
Use `Pipeline.prepare_context(..., refresh=True)`, `clear_context()`, HTTP refresh,
or CLI `--refresh-context`. Age starts before collection; close clears the cache.

`pipeline.as_evaluator()` adapts the merged eval worker's `(audio, context)`
callable contract to `PipelineOutput`, carrying selected text and measured stage
timings. The prepared harness defaults to CPU and 20 records; run model experiments
only after lead scheduling:

```powershell
& $python scripts/app_eval.py D:\contextvoice-data\datasets\synth-coding-pilot\manifest.jsonl `
  --limit 5 --device cpu --asr whisper --run-name app-pilot
```

Reports go to `D:\contextvoice-data\runs\app\<run-name>` by default. The harness
preserves eval's per-row error reporting and exits nonzero if any recording failed.
Real CPU pilot measurements are recorded below; this larger harness remains
available for later lead-scheduled experiments.

## Offline verification

```powershell
& $python -m pytest tests/app -q --basetemp D:\contextvoice-data\runs\app\pytest-temp
& $python scripts/app_smoke.py
```

Tests inject deterministic engines and mock clipboard/keyboard/focus. They need
no network, microphone, GPU, or models. The smoke script verifies injected fusion,
HTTP audio, and mocked desktop delivery and writes a small report to
`D:\contextvoice-data\runs\app\smoke.json`. These timings measure application
plumbing, not real ASR performance. Real microphone/global-hotkey operation and
model GPU latency remain unmeasured. Real CPU measurements are below.
No dependencies beyond the existing project scaffold are required.

## Real CPU pilot: 2026-10-12

Authorized fallback: `D:\contextvoice-data\lead-check-venv\Scripts\python.exe`.
Input: existing Kokoro `synth-pytest-0001.wav`, mono 16 kHz, **5.013375 s**;
actual pytest repository context (500 terms), cached models, actual fusion.
No GPU, downloads, paid/local LLM calls, live microphone recording or OS paste.
The exact reference identifier `pytest_configure` is in context but both engines
miss it: **0/1 target terms**. Real phoneme, decoder and resolver inference was
not enabled; decoder/resolver contracts use mocked LLM replies in offline tests.

Tiny.en base/rich/final: `document the pytest configure hook, and its parameters
for better understanding.` Turbo: `Document the Pytest configure hook and its
parameters for better understanding.` Base, rich and final are identical for
each engine. Full spans, annotations and all timings are saved in JSON.

Wall milliseconds; cold means a fresh model object, not reset OS disk caches.
Machine load and OS caches are uncontrolled. Pilot factories explicitly use
16 context hints. Repeated model comparison uses a 300-second context age;
the live loopback replay uses the application default 30 seconds.

| Engine / route | Cold wall | Warm wall | Cold context | Warm context | Cold ASR | Warm ASR |
|---|---:|---:|---:|---:|---:|---:|
| tiny.en pipeline | 4,596.50 | 1,030.88 / 1,099.63 | 2,723.01 | 6.97 / 6.35 | 1,830.89 | 1,011.09 / 1,082.65 |
| tiny.en ASGI API | 4,162.74 | 1,026.21 / 1,029.18 | 2,814.08 | 6.62 / 8.59 | 1,319.27 | 1,005.93 / 1,005.11 |
| tiny.en CLI process | 6,381.92 | — | 2,431.86 | — | 2,182.56 | — |
| turbo pipeline | 164,573.75 | 16,007.70 | 5,006.72 | 119.55 | 159,506.13 | 15,873.68 |
| turbo ASGI API | 50,463.42 | 14,963.99 | 10,129.52 | 10.63 | 40,270.99 | 14,909.26 |
| tiny.en loopback HTTP | 7,394.20 | 1,017.09 / 1,007.89 | See JSON | See JSON | See JSON | See JSON |

Fusion took 4.96–25.55 ms in pipeline/ASGI/CLI rows. JSON includes normalization,
collection, ASR, fusion and total stage latency. Tiny warm meets <1.5 s on this
single clip; cold startup and turbo CPU do not. No general accuracy claim or
production-engine default change follows from this pilot.

Real loopback HTTP PTT replay took **1,061.83 ms**, with one mocked clipboard
write and mocked Ctrl+V. Focus and key checks were injected; the user's composer
was never read or operated on. Explicit HTTP refresh returned 500 terms; server
and worker shutdown completed. Read-only device enumeration returned 109 host
API endpoint entries, 54 with input channels (not 54 distinct microphones).

**ASR-owner request:** default turbo + repository context failed during native
generation; direct reproduction failed after **55.34 s**. Actual cached tokenizer
and `WhisperModel.get_prompt` reproduce **450 combined prompt tokens vs 448
maximum** with 64 hints. With 16 hints: 254 tokens, 194 generation tokens remain.
ASR must bound initial prompt and hotwords jointly in tokens, reserving decoding
room. Pilot factories provide an explicit 16-hint workaround; ASR defaults are
unchanged. `app_prompt_probe.py` loads a tokenizer only, no model/GPU.

Read both independent review reports. The app fixes the public callable rich
input defect and preserves existing rich phone evidence. Incoming candidate
order remains the acceptance contract: accepted term first, abstention heard
first. The app does not accept every ambiguous candidate. Decoder abstention,
phone timing/coverage and lexical offsets
remain the decoder owner's lane; common-English alias acceptance/suggestions
remain fusion's lane. The reviewed 40-record replay showed 2/8 to 4/8 target hits
with 24 false terms and worse WER, so it is not evidence for enabling ambiguous
replacement. No context-owner junction/redaction/ranking defect is repaired by
caching, and no safe-default fusion claim is made until owner fixes are merged.
The fusion owner's conservative mode will retain common-language aliases as
heard-first suggestions; structural restoration and explicit identifier-dictation
opt-in remain fusion policy, not an app-side override.

Verified all **30** acoustic-cache records in
`D:\contextvoice-data\runs\phonetics-real\cpu-onnx`: encoded WAV SHA-256 against
manifest paths, manifest hash, model export-config hash/revision, inference config,
duration, finite probabilities and chronological phone intervals. The exploratory
same-clip app replay used **59 recognized phones**, retained the ASR output, and
still scored **0/1** terms. Historical phone inference was **1,435.15 ms**.
`verified-phone-replay.json` contains the full result and provenance. This reuses
predictions; its stage times exclude model inference and are not fresh E2E latency.
The ASR pilot originally recorded path/duration, not an encoded-byte hash;
phone-cache byte provenance is independently verified. Controls phones remain
pending, and no phonetic accuracy gain is claimed.

The measurements above are historical, before the ASR-hints default changed.
Their artifacts remain under `D:\contextvoice-data\runs\app-integration`.
Current scripts default to hints off and write new artifacts under
`D:\contextvoice-data\runs\app-polish`. To rerun with the same hint opt-in
(current fusion policy may differ):

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\app-polish\src;C:\Users\senni\contextvoice-wt\app-polish\scripts'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:CUDA_VISIBLE_DEVICES = ''
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $python scripts/app_pilot.py --engine tiny --asr-hints
& $python scripts/app_pilot.py --engine turbo --warm 1 --skip-cli --asr-hints
& $python scripts/app_http_pilot.py --asr-hints
& $python scripts/app_prompt_probe.py
& $python scripts/app_phone_replay.py
& $python -m pytest tests/app -q -p no:cacheprovider --basetemp D:\contextvoice-data\runs\app-polish\pytest-temp
```

Artifacts: `pilot-tiny.json`, `cli-tiny.json`, `pilot-turbo.json`,
`pilot-loopback-ptt.json`, `default-hint-diagnostic.json`. No dependencies installed.
**71 app tests pass**, including actual decoder/resolver APIs with mocked LLM,
public rich vs n-best routing, auto forwarding, cache expiry/file/Git invalidation,
refresh, deep-copy isolation, worker thread ownership and shutdown. Real physical
mic/hotkey/clipboard behavior, GPU latency and general accuracy remain unmeasured.
After rebasing on main `6d9b7c1`, app + fusion + decoder suites passed:
**207 passed in 11.63 s**, logged in `tests-final.txt` under the artifact directory.
The independent review's app public-callable regression passes with `--runxfail`;
its other production defects remain owner/lead follow-up.

## App polish verification: 2026-10-12

The integration branch was merged into `w/app-polish`, then app polish was rebased
onto main `8c033e6`. The new default is `PipelineOptions(asr_hints=False)`;
`fusion="auto"` and `fusion_mode="conservative"` remain selected. Plain CLI/desktop
and JSON API defaults remain unchanged. Local/cloud permissions remain independent
of hint selection, and remote desktop follows the server's engine configuration.

Offline verification: **101 app tests**, **305 app/ASR/fusion/decoder/resolver tests**
passed; four additional actual fusion-mode cases are skipped until the fusion
owner's `FusionConfig.mode` reaches main. These cases check both ambiguous phrases
under conservative and identifier-dictation modes. Log:
`D:\contextvoice-data\runs\app-polish\tests-final.txt`. Actual Whisper prompt/hotword
arguments and Parakeet warnings are checked using the real engine adapters with
injected CPU backends; no acoustic-model inference or accuracy measurement was
performed in this polish pass. Ruff lint/format, command help, and the injected
pipeline/HTTP/mocked-desktop smoke passed. No dependencies, paid calls, GPU jobs,
live recordings, or OS clipboard/paste operations were used.

The doctor wrapper is tested with an injected module and handles absence explicitly.
The separately owned doctor and fusion-mode implementations still need lead
integration before their production behavior can be checked from this branch.
