# ContextVoice — Windows alpha

Local-first dictation for coding agents, with project context to help preserve
identifier spelling. Transcribe a recording, run a loopback API, or hold a hotkey
to dictate into a terminal. Clipboard delivery and LLM processing are optional.

**Start with the [Windows quickstart](docs/QUICKSTART.md).** It uses the existing
Python 3.12 environment on D:, checks the runtime without inference, and keeps
models, audio, caches and results out of the repository. No API key is needed
for local ASR and fusion.

## First checks

From the checkout you intend to run, in PowerShell:

```powershell
Set-Location 'C:\Users\senni\contextvoice'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path $PWD.Path 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $python -m contextvoice.cli --help
& $python -m contextvoice.doctor --metadata-only
```

For a worker checkout, change only `Set-Location` to that worktree. Always set
`PYTHONPATH`: the shared editable installation can otherwise import main instead.
The doctor reads package/path/asset metadata; exit 0 means the inventory completed,
not that a model can transcribe. See [runtime diagnostics](docs/RUNTIME.md).

After the quickstart's storage setup and cached-model checks, use an existing
recording on D: (replace this example filename with yours):

```powershell
& $python -m contextvoice.cli transcribe 'D:\contextvoice-data\recordings\request.wav' `
  --repo 'C:\Users\senni\contextvoice' --device cpu --no-asr-hints `
  --fusion-mode conservative --output plain
```

The first transcription loads a model. CPU works without a CUDA setup but can
be slow with Whisper large-v3-turbo. The quickstart covers explicit CUDA selection,
Parakeet, desktop delivery, and a reusable local server.

## Defaults and permissions

Local Whisper ASR, **ASR hints off**, conservative fusion, no phoneme recognizer,
no decoder, no resolver, and plain text output. Context can still supply fusion
suggestions when ASR hints are off. Conservative fusion can restore some written
identifiers; it does not guarantee correct intent or spelling.

- `--asr-hints` opts into ASR biasing; it can insert identifiers never spoken.
- `--output annotated` exposes surviving alternatives. Desktop can prepend the
  interpretation note with `--include-system-note`; scores are not probabilities.
- `--paste` opts into clipboard replacement and Ctrl+V, without pressing Enter.
- `--allow-remote` opts into a non-loopback API listener/client; listeners also
  require a bearer token. Audio is sent to the chosen server.
- An LLM stage requires `--resolver llm` or `--decoder ...`. Local Ollama has no
  provider charge but uses resources. A paid OpenRouter model additionally requires
  explicit model selection, `--allow-cloud`, BYOK and a positive budget. Transcript
  and supplied context then leave the machine.

## What this alpha establishes

Actual CUDA ASR worked on the development RTX 3060 12 GiB. On one synthetic
5.000-second clip, three warm runs inside a held model session had medians of
**406.95 ms for Whisper turbo** and **70.16 ms for Parakeet**. Cold wall times
were **14.32 s** and **23.56 s**. These are engine smoke timings, not desktop or
end-to-end latency promises; the app releases CUDA models between requests.
See [ASR measurements](docs/ASR_MEASUREMENTS.md).

Accuracy remains a research question. In the tiny.en CPU synthetic negative
controls, project hints recovered **21/25** positive targets versus **3/25**
without hints, but inserted false terms in **38/100** negatives versus **0/100**.
This evidence concerns that model and corpus, not turbo, Parakeet or human speech.
See [controls and provenance](docs/CONTROLS.md). Generated coding requests and
context term selection introduce synthetic bias. There is **no established robust
accuracy win from recognized phones or LLM decoding/resolution**. Microphone,
global hotkey, focus and OS paste behavior still need manual Windows validation.

## Further reading

- [Quickstart and troubleshooting](docs/QUICKSTART.md)
- [Release checklist and evidence requirements](docs/RELEASE_CHECKLIST.md)
- [App, HTTP API and lifecycle contracts](docs/APP.md)
- [Annotated format and downstream system note](docs/RICH_FORMAT.md)
- [Fusion policy](docs/FUSION.md), [context collector](docs/CONTEXT.md),
  [experimental decoder](docs/DECODER.md)
- [Architecture](docs/ARCHITECTURE.md), [sprint plan](docs/PLAN.md),
  [current integration status](docs/STATUS.md)
