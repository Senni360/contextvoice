# Windows quickstart (original development machine)

> This is the runbook for the shared development setup on the author's machine
> (D: drive, shared venv, worker checkouts). For a normal install, follow the
> [README](../README.md). The flags and safety notes below still apply.

This alpha runs from source using the shared **Python 3.12** environment at
`D:\contextvoice-data\venv\Scripts\python.exe`. **D: is required for this Windows
setup**, with space for the environment, existing models, data, caches and temporary
files. Use PowerShell. A provisioned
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
$env:UV_PROJECT_ENVIRONMENT = 'D:\contextvoice-data\venv'
$env:UV_PYTHON_DOWNLOADS = 'never'
$env:RUFF_CACHE_DIR = 'D:\contextvoice-data\runs\release-refresh\ruff-cache'
$env:TEMP = 'D:\contextvoice-data\tmp'
$env:TMP = $env:TEMP
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OPENROUTER_BUDGET_USD = '0'
New-Item -ItemType Directory -Force -Path $env:TEMP, `
  'D:\contextvoice-data\recordings', 'D:\contextvoice-data\runs\quickstart' | Out-Null
```

In a worker checkout, replace the first path with your worktree, for example
`C:\Users\senni\contextvoice-wt\release-refresh`. Run all later commands in that
same checkout. `PYTHONPATH` selects its source even when the shared editable
installation points at main. These environment settings apply to this shell;
repeat them in a second terminal when starting a server/client pair.

Everything large belongs on D:, including test scratch and exported results.
The Hugging Face offline settings prevent ordinary hub downloads; they are not
a network sandbox for arbitrary code or an explicitly selected remote/LLM stage.
Keep decoder/resolver disabled for local ASR. The zero cloud budget supplies an
additional paid-call guard.

If the interpreter is missing, have the runtime owner provision the D: venv
using [RUNTIME.md](RUNTIME.md). Do not create a repo `.venv` or change the shared
environment while any process uses it. Existing models and datasets are already
under D: on the development machine; installation is not a prerequisite for the
read-only checks below.

For reproducing a provisioned environment, use the locked install helper in
[RUNTIME_INSTALL.md](RUNTIME_INSTALL.md). A plain sync can overwrite the GPU ONNX
Runtime with the CPU wheel even when both metadata versions match. The helper
performs `uv sync --locked`, then reinstalls CPU first and GPU last, followed by
a fresh-process file-ownership/import audit. It needs a current `uv.lock`, uv on
PATH and an existing D: venv. Full sync can remove extra packages and install
Torch; it is a separate operator action:

```powershell
# ONLY after ALL users of the target environment have stopped:
& $python -B scripts/runtime_install.py --python $python --sync --workers-stopped
```

`--workers-stopped` is an operator attestation, not automatic process detection.
Add `--offline` for a populated-cache-only install; missing cached dependencies
cause failure. `--repair` instead of `--sync` repairs only the two ORT wheels.
Reaudit ownership after any operation touching either wheel. Provider names or
matching metadata alone do not prove GPU session readiness. No sync, repair or
installation was performed for this guide.

The lead-reported shared-runtime ownership snapshot has CPU distribution metadata **1.31.0**
and GPU metadata **1.24.4**, with all **325 GPU RECORD hashes matching**. Matching
GPU ownership does not establish that both distributions match the locked pins.
The lead plans final repair after every target-environment user has stopped;
that repair and final current-environment acceptance are still pending.

## 2. Inspect without inference

```powershell
& $python -m contextvoice.cli --help
& $python -m contextvoice.cli transcribe --help
& $python -m contextvoice.cli serve --help
& $python -m contextvoice.cli desktop --help
& $python -m contextvoice.doctor --help
& $python -m contextvoice.doctor --metadata-only
& $python -m contextvoice.doctor --json --metadata-only `
  | Set-Content -Encoding utf8 'D:\contextvoice-data\runs\quickstart\doctor.json'
```

These metadata-only checks skip Torch/ORT imports. They run no inference, create
no model/session, make no network request, read no `.env`, and install nothing.
The doctor without `--metadata-only` additionally imports Torch/ORT and inspects
CUDA availability and advertised providers; that broader check is separate.
`python -m contextvoice.cli doctor --metadata-only` is also available.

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
  --no-asr-hints --fusion-mode conservative --output annotated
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
suggestions. Annotated output is recommended for agents, although CLI delivery
defaults to plain. Supply recent, relevant context: a repository inventory may
omit the term you meant, and irrelevant terms can produce wrong restorations.
For an ASR-only comparison, add `--fusion none`. Supply small relevant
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
  --no-asr-hints --fusion-mode conservative --output annotated --max-seconds 30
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

## 6. Use the browser console and loopback API

In another terminal with the same environment setup:

```powershell
& $python -m contextvoice.cli serve --host 127.0.0.1 --port 8000 `
  --device cpu --no-asr-hints --fusion-mode conservative
```

Open **http://localhost:8000/console/**, including the final slash. Port 8000
is explicit here; the CLI default remains 8765. Use this same hostname and port
throughout the browser session: `localhost` and `127.0.0.1` are different origins.
The source checkout must contain `web/index.html`; packages need the bundled web
assets. A checkout/package without assets returns 404 at `/console/`.

Choose an existing WAV/FLAC or explicitly press **Record microphone**, grant
permission, then Stop. Press **Transcribe audio**, inspect warnings and alternatives,
select **Annotated** for agent delivery, and use **Copy text** when ready. Copy
requires that explicit action; nothing is automatically pasted or submitted.
Browser FLAC decoding varies; use PCM WAV if decoding fails. Cancelling a request
stops browser waiting, while accepted native server work may continue.

Enter the optional **Repository path on the server** explicitly, for example
`C:\Users\senni\contextvoice`. The server owner must choose a path meaningful on
that machine; it does not upload the browser user's repository. Refresh context
after relevant edits. ASR, device, hints, warm residency and BYOK stages are chosen
when starting the server; console controls do not reconfigure them. The service
readout describes configuration and residency, not transcription correctness.

The console uses local assets and same-origin API requests, with no CDN, external
fonts or analytics. The OpenAPI schema remains **`/openapi.json`**. Interactive
Swagger/ReDoc pages at `/docs` and `/redoc` are disabled in the offline release
configuration because their default assets use external CDNs; use the console
and schema instead.

The alpha console does **not support token-enabled servers**. A configured bearer
token remains required for the page and every API route; normal browser navigation
cannot attach it. Use native CLI/HTTP clients for authenticated access. See
[WEB_BRIDGE.md](WEB_BRIDGE.md) and [WEB_CONSOLE.md](WEB_CONSOLE.md).

From the client terminal:

```powershell
curl.exe --fail --silent --show-error 'http://localhost:8000/health'
& $python -m contextvoice.cli desktop --server-url 'http://localhost:8000' `
  --repo $repo --output annotated --include-system-note
```

This client prints without pasting; add `--paste` only when wanted. A direct file
request, with the repo query encoded by PowerShell:

```powershell
$repoQuery = [Uri]::EscapeDataString($repo)
curl.exe --fail --silent --show-error -H 'Content-Type: audio/wav' `
  --data-binary "@$audio" `
  "http://localhost:8000/transcribe?repo=$repoQuery&output=json" `
  --output 'D:\contextvoice-data\runs\quickstart\http-request.json'
```

Server options control ASR, hints, fusion, device, decoder/resolver and cloud
permission; desktop engine flags do not reconfigure a `--server-url` server.
Default encoded audio limit is **32 MiB**, decoded duration **60 seconds**,
desktop recording **30 seconds**. One HTTP transcription is admitted at a time;
busy requests return 409. Browser requests must match the same literal loopback
scheme, hostname and port; foreign/null Origins are rejected with no CORS grant.
Context reuse is bounded to 30 seconds by default; use file CLI `--refresh-context` or the
API's context-refresh endpoint after relevant edits. See [APP.md](APP.md).

CPU backends can cache in this process. **Warm residency defaults to false**;
CUDA backends release after each request to share the GPU. `/health`, console
startup and context refresh do not preload or validate models.

To retain ASR during an agreed exclusive CUDA slot, restart the server with:

```powershell
& $python -m contextvoice.cli serve --host 127.0.0.1 --port 8000 `
  --device cuda --no-asr-hints --fusion-mode conservative --warm-model
```

The **first valid clip** lazily loads ASR; invalid audio and health reads do not.
Successful later clips reuse it. CUDA retains VRAM and the shared GPU lock even
while idle, until Ctrl+C/normal shutdown or failure/cancellation cleanup. There is
no idle timeout; shutdown drains accepted native work before release. Other GPU
users must wait, so do not leave this server running past its exclusive slot.
Warm mode retains ASR only and changes no hint/fusion/cloud defaults.
Local `desktop --warm-model` also works; with `desktop --server-url`, put
`--warm-model` on `serve` instead.

Plan for roughly **20–50 seconds on cold first use**, with longer waits possible
on CPU or under contention. This is a planning allowance, not a timing guarantee.
Steady cached-context targets exclude startup and explicit precollection. The
partial actual warm HTTP run completed 8/12 Whisper cached requests: first use
22.09 s, then seven steady requests at p50/p95 409/1,285 ms. Adding their context
precollection raised steady p95 to 12,907 ms. Parakeet returned 0/12 before a
35-second first-request timeout. Neither full-cohort product latency nor universal
sub-1.5-second delivery is established. The separate retained pipeline diagnostics
are documented in [MODEL_RESIDENCY.md](MODEL_RESIDENCY.md) and
[PERFORMANCE_RELEASE.md](results/PERFORMANCE_RELEASE.md).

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

## 8. Optional native BYOK resolution

No API key is needed for local ASR, fusion or the loopback console. No LLM is used
by default. The console has no key-entry control. Configure optional resolution
through native CLI/server flags: `--resolver llm --model ollama/...` for local
Ollama, or an explicit OpenRouter model plus `--allow-cloud`, BYOK and a positive
budget for paid cloud processing. To deliberately use an already running local Ollama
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

For an explicit env-file route, set a nonempty absolute `CONTEXTVOICE_ENV` path
in each launching process before importing the app. Already-set process values
remain in place. Root commit `1136d8f` wires the portable helper: the default is
the source checkout's `.env`, a linked worktree's common main `.env`, or wheel
launch cwd `.env`. Explicit env overrides and D: storage requirements are unchanged.
The lead verified 101 scoped tests and Ruff with fake env loaders; this proves
path-selection behavior, not that a user's credentials were loaded. The earlier
[wheel audit](RELEASE_AUDIT.md) personal-root limitation is historical; the final
wheel recheck after the remaining app fixes is pending. See
[path helper](../src/contextvoice/config_paths.py) and
[config wiring](../src/contextvoice/config.py).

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
  collection and default per-call release contribute to response time. Opt into
  `--warm-model` only with exclusive GPU ownership. Steady cached timings exclude
  cold first use and precollection; do not report them as full delivery latency.
- **Console 404/401:** verify bundled assets and the exact `/console/` URL.
  Token-enabled servers require a native authenticated client in this alpha.
- **Wrong identifier or ordinary word changed:** keep hints off and fusion
  conservative, inspect JSON/annotated output, or compare with `--fusion none`.
  Narrow relevant context; do not infer correctness from a high score.
- **Paste skipped:** verify focus stayed on the same control and release all
  modifiers. Read terminal output first. OS delivery has only mocked automated
  coverage until a manual check is recorded.

The alpha is English-focused, uses bounded heuristic context collection and
uncalibrated candidate scores, and lacks production speech validation. TTS coding
requests, selected source identifiers, and synthetic negative controls bias the
available evidence. Completed synthetic holdout aliases reach 52/234 (22.22%)
with production context versus 129/234 (55.13%) with standin context; raw ASR is
22/234 (9.40%). The larger result depends on the target-rich generation context.
Production/standin hints reach 25/234 and 32/234. Realistic collector coverage and
context mismatch remain limits; recent relevant Markdown/chat can supply useful
terms but does not guarantee intent. Phones added zero incremental gain in
deterministic fusion over aliases. The matched LLM research route instead
trades recall for fewer false terms: phone/no-phone targets 136/234 versus
140/234, FA 20 versus 32, WER 620/1603 versus 602/1603. The net FA reduction of
12 comprises 13 removed and one new false term. Aliases have 129/234 targets,
FA18 and WER636/1603. The research 5% coverage gate is not the production 50%
default. See [context coverage](results/CONTEXT_ABLATION.md),
[fusion policy/evidence](FUSION.md) and
[matched decoder research](results/DECODER_CONTROLS.md). LLM stages remain experimental.
There is no validated universal sub-1.5-second desktop latency claim.
