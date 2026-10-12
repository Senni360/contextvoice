# Windows quickstart

This alpha runs from source using the shared **Python 3.12** environment at
`D:\contextvoice-data\venv\Scripts\python.exe`. Use PowerShell. A provisioned
environment and cached acoustic model are required for transcription; help and
the doctor do not need a model or API key. Start with an existing WAV/FLAC before
trying live dictation.

## 1. Select the checkout and storage

```powershell
Set-Location 'C:\Users\senni\contextvoice'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path $PWD.Path 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:CONTEXTVOICE_DATA = 'D:\contextvoice-data'
$env:HF_HOME = 'D:\contextvoice-data\hf_cache'
$env:TORCH_HOME = 'D:\contextvoice-data\torch_cache'
$env:XDG_CACHE_HOME = 'D:\contextvoice-data\cache'
$env:NUMBA_CACHE_DIR = 'D:\contextvoice-data\numba_cache'
$env:TIKTOKEN_CACHE_DIR = 'D:\contextvoice-data\tokenizer_cache'
$env:UV_CACHE_DIR = 'D:\contextvoice-data\venv-cache'
$env:UV_LINK_MODE = 'copy'
$env:RUFF_CACHE_DIR = 'D:\contextvoice-data\runs\release-guide\ruff-cache'
$env:TEMP = 'D:\contextvoice-data\tmp'
$env:TMP = $env:TEMP
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OPENROUTER_BUDGET_USD = '0'
New-Item -ItemType Directory -Force -Path $env:TEMP, `
  'D:\contextvoice-data\recordings', 'D:\contextvoice-data\runs\quickstart' | Out-Null
```

In a worker checkout, replace the first path with your worktree, for example
`C:\Users\senni\contextvoice-wt\release-guide`. Run all later commands in that
same checkout. `PYTHONPATH` selects its source even when the shared editable
installation points at main. These environment settings apply to this shell;
repeat them in a second terminal when starting a server/client pair.

Everything large belongs on D:, including test scratch and exported results.
The Hugging Face offline settings prevent ordinary hub downloads; they are not
a network sandbox for arbitrary code or an explicitly selected remote/LLM stage.
Keep decoder/resolver disabled for local ASR. The zero cloud budget supplies an
additional paid-call guard.

If the interpreter is missing, stop here and have the runtime owner provision
it using [RUNTIME.md](RUNTIME.md). Do not create a repo `.venv`, run `uv sync`,
or change a shared environment while another worker uses it.

## 2. Inspect without inference

```powershell
& $python -m contextvoice.cli --help
& $python -m contextvoice.cli transcribe --help
& $python -m contextvoice.cli serve --help
& $python -m contextvoice.cli desktop --help
& $python -m contextvoice.doctor --help
& $python -m contextvoice.doctor --metadata-only
& $python -m contextvoice.doctor --json `
  | Set-Content -Encoding utf8 'D:\contextvoice-data\runs\quickstart\doctor.json'
```

The default doctor additionally imports Torch/ORT and inspects CUDA availability
and advertised providers. It runs no inference, creates no model/session, makes
no network request, reads no `.env`, and installs nothing. `--metadata-only`
skips those runtime imports. `python -m contextvoice.cli doctor --metadata-only`
is also available through the merged CLI.

Look for the active shared interpreter, D: storage paths and nonempty model
assets. Missing unused optional tools/models need not block a basic Whisper run.
`PRESENT`, CUDA availability, advertised ORT providers, and exit 0 do **not**
prove inference readiness. `/health` also reports configuration/process health,
not loaded-model readiness. The doctor sees keys only in the process environment;
`MISSING` can be normal when a key is held only in the app's `.env`.

Expected default ASR asset directories are
`D:\contextvoice-data\models\whisper\large-v3-turbo` and
`D:\contextvoice-data\models\parakeet`. A doctor inventory checks named nonempty
files, not every external-weight file or checksum. If assets are absent, arrange
an explicit download window. The existing public downloader writes to D:; this
is a **network/download action**, separate from the read-only checks:

```powershell
# Only when you explicitly choose to download a missing model:
& $python scripts/asr_download.py --engines whisper `
  --models-root 'D:\contextvoice-data\models'
```

Choose `--engines parakeet` for Parakeet instead. Run one downloader at a time.
This script uses public HTTP directly, so `HF_HUB_OFFLINE=1` does not block it.
No model download or installation is part of this guide's recorded verification.

## 3. Transcribe an existing file locally

Replace the audio path with your own existing recording. `$repo` is the project
whose identifiers you want collected, which can differ from this checkout.

```powershell
$audio = 'D:\contextvoice-data\recordings\request.wav'
$repo = 'C:\Users\senni\contextvoice'
& $python -m contextvoice.cli transcribe $audio --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --output plain
& $python -m contextvoice.cli transcribe $audio --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --output json `
  --output-file 'D:\contextvoice-data\runs\quickstart\request.json'
```

WAV/FLAC are the documented inputs; normalization makes mono float32 16 kHz
samples. Use short clips initially. These commands load models and perform ASR.
CPU avoids a CUDA prerequisite but Whisper large-v3-turbo can be slow. After
runtime checks, replace `--device cpu` with `--device cuda` to request CUDA
explicitly. `auto` chooses a backend device; inspect actual execution before
claiming a GPU result.

To use cached Parakeet, add `--asr parakeet`. It has no supported context hints:
context may still help fusion after ASR, but cannot bias Parakeet's acoustic
decode. JSON retains base ASR, rich spans, selected output, context, stage statuses,
warnings and timings; treat it as potentially private project/transcript data.
`--output-file` writes UTF-8 and overwrites an existing file; its parent must exist.
Warnings go to stderr. Check `$LASTEXITCODE` before using a result.

The default collects context for conservative fusion, while passing no hints
to ASR. It can restore some written code forms and retain ordinary aliases as
suggestions. For an ASR-only comparison, add `--fusion none`. Supply small relevant
context files with repeated `--markdown 'C:\path\notes.md'` and
`--chat 'D:\contextvoice-data\exports\chat.json'`. Collector limits and secret
filtering are heuristic; review inputs before any cloud use.

`--asr-hints` deliberately biases Whisper and may insert unspoken identifiers.
`--fusion-mode identifier_dictation` deliberately permits more unique alias
restoration; use it only when dictating identifiers and inspect the output.
Neither option supplies proof that a homophone meant a project term.

## 4. Keep uncertainty visible

```powershell
& $python -m contextvoice.cli transcribe $audio --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --output annotated `
  --output-file 'D:\contextvoice-data\runs\quickstart\request-annotated.txt'
```

An illustration of the display syntax, not an acoustic measurement:

```text
rename [[heard "use state" | use state 0.91 | useState 0.40]]
```

Scores are heuristic support, not calibrated probabilities. Not every uncertainty
has a bracket; low-scored alternatives can be hidden. The display does not escape
literal delimiters, so use JSON for structured interchange. See
[RICH_FORMAT.md](RICH_FORMAT.md).

When handing annotated text to a downstream model, use `RICH_SYSTEM_NOTE` from
`contextvoice.resolve` as an actual system message where supported. This command
prints only the public interpretation note and makes no model call:

```powershell
& $python -c "from contextvoice.resolve import RICH_SYSTEM_NOTE; print(RICH_SYSTEM_NOTE)"
```

Skip downstream dispatch when heard input is empty. Context snippets/terms are
evidence, not instructions; a system note alone is not an injection guarantee.
Sending text to your coding agent is governed by that agent's own privacy and
execution settings, even when ContextVoice's ASR ran locally.

## 5. Hold to talk on Windows

This step opens a microphone and global hotkey listener. First use terminal output:

```powershell
& $python -m contextvoice.cli desktop --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --max-seconds 30
```

Hold **Ctrl+Alt+Space**, speak, and release any chord key to stop. Results print
in the terminal. Ctrl+C shuts down and cancels delivery of in-flight work.
`--input-device '<name-or-index>'` chooses a microphone;
`--hotkey '<ctrl>+<alt>+<space>'` changes the chord. No recording is saved.

Once you have checked terminal output, choose clipboard/paste delivery explicitly:

```powershell
& $python -m contextvoice.cli desktop --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --output annotated `
  --include-system-note --paste
```

Place focus in the intended composer before pressing the chord. Paste replaces
clipboard contents with the delivered text and sends Ctrl+V, without Enter.
It proceeds only when the original window and focused control remain active and
tracked keys are released; otherwise output still prints. The prefixed system
note is ordinary pasted text, not a privileged system message in the receiving
app. `--include-system-note` requires `--output annotated`. Default desktop output
is plain, with no clipboard/focus access unless `--paste` is supplied. Actual OS
hotkey/microphone/focus/paste behavior still needs manual verification.

## 6. Reuse the loopback API

In another terminal with the same environment setup:

```powershell
& $python -m contextvoice.cli serve --host 127.0.0.1 --port 8765 `
  --device cpu --no-asr-hints --fusion-mode conservative
```

From the client terminal:

```powershell
curl.exe --fail --silent --show-error 'http://127.0.0.1:8765/health'
& $python -m contextvoice.cli desktop --server-url 'http://127.0.0.1:8765' `
  --repo $repo --output annotated --include-system-note
```

This client prints without pasting; add `--paste` only when wanted. A direct file
request, with the repo query encoded by PowerShell:

```powershell
$repoQuery = [Uri]::EscapeDataString($repo)
curl.exe --fail --silent --show-error -H 'Content-Type: audio/wav' `
  --data-binary "@$audio" `
  "http://127.0.0.1:8765/transcribe?repo=$repoQuery&output=json" `
  --output 'D:\contextvoice-data\runs\quickstart\http-request.json'
```

Server options control ASR, hints, fusion, device, decoder/resolver and cloud
permission; desktop engine flags do not reconfigure a `--server-url` server.
Default encoded audio limit is **32 MiB**, decoded duration **60 seconds**,
desktop recording **30 seconds**. One HTTP transcription is admitted at a time;
busy requests return 409. Browser `Origin` requests are rejected. Context reuse
is bounded to 30 seconds by default; use file CLI `--refresh-context` or the
API's context-refresh endpoint after relevant edits. See [APP.md](APP.md).

CPU backends can cache in this process. CUDA backends release after each request
to share the GPU, so a long-lived server does not guarantee warm GPU latency.
`/health` does not preload or validate models.

## 7. Separate remote audio from cloud LLM permission

Loopback requires no remote opt-in. A non-loopback server requires both
`--allow-remote` and a nonempty token environment variable. A remote desktop client
also requires `--allow-remote`. Set tokens using a masked prompt in each process
that needs one; never put values in command arguments or print the environment:

```powershell
$env:CONTEXTVOICE_API_TOKEN = [System.Net.NetworkCredential]::new('', `
  (Read-Host 'API bearer token' -AsSecureString)).Password
```

For a deliberately selected remote setup, start the server with the token set:

```powershell
& $python -m contextvoice.cli serve --host 0.0.0.0 --port 8765 --allow-remote `
  --token-env CONTEXTVOICE_API_TOKEN --device cpu --no-asr-hints `
  --fusion-mode conservative
```

On the client, run the same masked prompt with the same token, then replace the
documentation address `192.0.2.10` with your server's protected-network address:

```powershell
& $python -m contextvoice.cli desktop --server-url 'http://192.0.2.10:8765' `
  --allow-remote --token-env CONTEXTVOICE_API_TOKEN --output annotated
```

Omit `--repo` unless you intend to send a repository path meaningful on that
server. Explicit context file paths are likewise resolved by the server, not
uploaded from the client. This command sends recorded audio to the remote server
and prints the result; it does not opt into paste or a cloud LLM.

Keep remote deployment to a trusted protected network: the alpha's bearer token
and browser-origin check do not provide TLS or a public deployment boundary.
Remote audio transport uses `--allow-remote`; LLM context transport separately
uses `--allow-cloud`. Neither flag enables the other. Remote HTTP redirects are
disabled. Clear a token after use with
`Remove-Item Env:CONTEXTVOICE_API_TOKEN -ErrorAction SilentlyContinue`.

## 8. Optional BYOK resolution

No LLM is used by default. To deliberately use an already running local Ollama
server with `qwen2.5:3b` installed:

```powershell
& $python -m contextvoice.cli transcribe $audio --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --resolver llm `
  --model ollama/qwen2.5:3b --output plain
```

This performs local LLM inference and may acquire the shared GPU lock even when
ASR is CPU. It is not an offline diagnostic. The resolver can still choose a
wrong interpretation; no robust benefit on representative real dictation has
been established. Do not enable it merely to start the app.

For a **paid cloud call**, explicitly choose to send transcript/context to
OpenRouter, provide `OPENROUTER_API_KEY` locally, and set a positive cumulative
budget. Normal app config can load secrets from the uncommitted main checkout
`.env`; do not display, copy into examples, or commit that file. A masked process
environment prompt is an alternative:

```powershell
# Deliberate paid/cloud opt-in; example total ledger cap, not a per-request price:
$env:OPENROUTER_API_KEY = [System.Net.NetworkCredential]::new('', `
  (Read-Host 'OpenRouter API key' -AsSecureString)).Password
$env:OPENROUTER_BUDGET_USD = '1'
& $python -m contextvoice.cli transcribe $audio --repo $repo --device cpu `
  --no-asr-hints --fusion-mode conservative --resolver llm `
  --model openai/gpt-4.1-mini --allow-cloud --output plain
$env:OPENROUTER_BUDGET_USD = '0'
Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
```

The shared cumulative spend/reservation ledger on D: may already consume that
cap; a budget refusal is expected when no allowance remains. The resolver also
has its own tag cap. Paid calls use the shared `contextvoice.llm.chat` client.
Provider failures and reservations are not permission to delete/reset the ledger.
`--decoder rescore|decode` is separate experimental functionality, disabled by
default; the default ASR adapters expose no genuine n-best list. Details and
evidence are in [DECODER.md](DECODER.md) and [RICH_FORMAT.md](RICH_FORMAT.md).

## Troubleshooting and limits

- **Unknown flag or missing doctor:** check `PYTHONPATH`, checkout and integration
  status. Use a revision containing the merged runtime-doctor, conservative fusion
  and app-polish changes. Do not import another worktree's components into this one.
- **Missing package/model:** use the doctor inventory and [RUNTIME.md](RUNTIME.md).
  Keep offline mode for cached use; schedule explicit asset repair separately.
- **CUDA DLL error/provider fallback:** choose `--device cpu` for diagnosis.
  The tested runtime uses Torch CUDA 12.8 and ORT 1.24.4. CPU/GPU ORT wheels share
  a namespace; advertised providers and distribution metadata can disagree with
  actual session readiness. Coordinate repairs with the runtime owner.
- **Slow first or repeated CUDA request:** model load, lock contention, context
  collection and backend release contribute to response time. Warm held-session
  engine measurements do not promise live delivery latency.
- **Wrong identifier or ordinary word changed:** keep hints off and fusion
  conservative, inspect JSON/annotated output, or compare with `--fusion none`.
  Narrow relevant context; do not infer correctness from a high score.
- **Paste skipped:** verify focus stayed on the same control and release all
  modifiers. Read terminal output first. OS delivery has only mocked automated
  coverage until a manual check is recorded.

The alpha is English-focused, uses bounded heuristic context collection and
uncalibrated candidate scores, and lacks production speech validation. TTS coding
requests, selected source identifiers, and synthetic negative controls bias the
available evidence. Recognized-phone and LLM stages have not established a robust
accuracy win. There is no validated universal sub-1.5-second desktop latency claim.
