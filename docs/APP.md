# Application alpha

The application assembles the independently built engines. It provides a file CLI,
a local FastAPI API, and a Windows hold-to-talk client. No GUI is needed. Model
imports and microphone/clipboard dependencies are lazy. Importing the app or asking
for CLI help does not download a model or make a network call.

## Run on Windows

Always select this checkout's source with `PYTHONPATH`; the editable installation
in the shared environment points at the lead checkout.

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\app\src'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
# While the shared sync finishes, use the authorized CPU fallback instead:
# $python = 'D:\contextvoice-data\lead-check-venv\Scripts\python.exe'
& $python -m contextvoice.cli transcribe audio.wav --repo .
& $python -m contextvoice.cli transcribe audio.wav --repo . --output annotated
& $python -m contextvoice.cli transcribe audio.wav --repo . --output json
```

The installed entry point is also `contextvoice transcribe audio.wav --repo .`.
`--output-file result.json` writes UTF-8. Warnings go to stderr, keeping stdout
valid JSON. `--markdown PLAN.md` is repeatable; `--chat chat.json` adds a chat export.

The default is local Whisper, no phoneme model, automatic fusion when available,
no decoder, and no resolver. ASR is required: an unmerged ASR component produces an
actionable error instead of a fabricated transcript. If the context collector or
automatic fusion is missing, transcription continues with a visible warning.
An explicitly selected optional component must be available.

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
config. Local model engine construction and inference, including Ollama decoding
and resolution, are covered by `util.gpu_lock`.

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
parameters. Output defaults to JSON; plain and annotated return UTF-8 text.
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

## Windows push-to-talk

```powershell
& $python -m contextvoice.cli desktop --repo .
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
model settings; an explicit `--device` is passed when supported. Unknown required
arguments produce an actionable contract error before invoking the component.

Custom CLI stages accept `module:attribute`; ASR/phonetics attributes are engine
constructors and other attributes are functions. Custom decoder functions may
declare `rich`, `transcript`, `phones`, `ctx`, `audio`, and `model`; the adapter passes
only supported named parameters. They return `RichTranscript`, `Transcript`, or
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
this. `Pipeline.close()` releases only engines it assembled, leaving injected
engines caller-owned. The server retains engine objects until shutdown. The shared
ASR implementation caches CPU backends and releases GPU backends between calls;
app assembly follows that engine lifetime policy. Close a pipeline between GPU
experiments to release its remaining model references.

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
This prepares real experiments; the app worker has not run real models.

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
model latency must be measured after the engine branches and shared GPU environment
are ready. No dependencies beyond the existing project scaffold are required.
