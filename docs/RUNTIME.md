# Runtime doctor

Run the standalone, read-only inventory from this worktree. It has no new dependencies.
`--json` emits the same information as the console report; `--metadata-only` avoids importing
torch and ONNX Runtime. Exit 0 means the inventory completed, **not** that a pipeline is ready.
Missing packages, devices, tools and assets are reported rather than causing a traceback.

```powershell
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\runtime-doctor\src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HOME = 'D:\contextvoice-data\hf_cache'
$env:TORCH_HOME = 'D:\contextvoice-data\torch_cache'
$env:XDG_CACHE_HOME = 'D:\contextvoice-data\cache'
$env:NUMBA_CACHE_DIR = 'D:\contextvoice-data\numba_cache'
$env:TIKTOKEN_CACHE_DIR = 'D:\contextvoice-data\tokenizer_cache'
$env:UV_CACHE_DIR = 'D:\contextvoice-data\venv-cache'
$env:UV_LINK_MODE = 'copy'
& $python -m contextvoice.doctor
& $python -m contextvoice.doctor --json
& $python -m contextvoice.doctor --json --metadata-only
```

Optional report storage (all output on D:):

```powershell
New-Item -ItemType Directory -Force D:\contextvoice-data\runs\runtime-doctor | Out-Null
& $python -m contextvoice.doctor --json | Set-Content -Encoding utf8 D:\contextvoice-data\runs\runtime-doctor\doctor.json
```

The report inventories the **current interpreter**. The shared-venv check compares its
executable to the shared Python path; if another interpreter is active, it does not pretend
to know the shared venv's installed versions. Data/cache paths use the project defaults or
process environment overrides, without importing `config.py` or changing the environment.
Directories are never created by the doctor. Missing cache directories are normal before
first use. Paths outside D: are flagged, and free space is measured on the containing volume.

## What a successful inventory proves

- Package versions come from installed distribution metadata; they do not prove every import
  works. Torch and ORT imports are separately checked by the default lightweight mode.
- Torch checks CUDA availability and device properties, without tensor allocation or inference.
- ORT lists advertised providers and whether `preload_dlls` exists. It creates no session,
  preloads no DLLs, and cannot prove that CUDA session creation will succeed.
- Model checks require nonempty named files, and inspect the phonetics HF snapshot directories.
  They do not validate checksums, ONNX external-data references, tokenizer compatibility,
  every auxiliary file, or successful model loading. `inference_readiness` stays `NOT_TESTED`.
- `ffmpeg` and `ollama` checks find executables on PATH. They do not execute either tool or
  contact Ollama. Run `ffmpeg -version`, `ollama --version`, and `ollama list` locally for those
  checks; executable presence does not establish an Ollama server or installed model.

`GET /health` on the app reports configured engines/policy and busy state. The constructors
and server are lazy: a successful health response can coexist with missing model assets,
missing backend packages, or failed CUDA DLL initialization. Actual model readiness needs
successful inference on nonempty audio, with the actual execution provider recorded. Read
`docs/APP.md` and `src/contextvoice/asr/README.md` for that contract.

## Secrets and budget

Keys are reported only as `PRESENT` or `MISSING` for the process environment. The doctor never
reads `.env`; a key available only there will report `MISSING` even though the normal app's
configuration may later load it. No key values, lengths, exception messages, prompt text,
or ledger rows are printed. Known process-environment credentials are also redacted if
embedded in a reported path. Python-level probe stdout/stderr are suppressed.

The spend ledger is an **unlocked read-only snapshot**, so concurrent writers may make it
temporarily incomplete. Costs include unresolved reservations using the shared client's
additive accounting; age never refunds a reservation. The doctor reports ledger age
(stale after 24 hours) and unresolved reservations older than one hour. Missing, corrupt,
unreadable ledgers and invalid budgets have unknown remaining allowance. A snapshot's
remaining budget is informational and never authorizes calls. This worker's spend cap is
$0, and the doctor never imports the cloud client, queries prices, or sends any request.

## Explicit next actions

The doctor never installs or repairs packages automatically. For an absent ordinary package,
install only the needed dependency into the existing shared venv; do not run `uv sync`:

```powershell
uv pip install --python $python faster-whisper
# Only if the optional research backend is absent:
uv pip install --python $python 'openai-whisper==20250625'
uv pip check --python $python
```

Both `onnxruntime` and `onnxruntime-gpu` own the `onnxruntime` import namespace. An overlapping
installation can have two metadata versions while importing only the last-written binaries.
Have the lead coordinate a single GPU distribution for inference and, if dependencies
require the CPU distribution, a separate CPU synthesis environment. Inspect dependency
requirements before uninstalling either distribution. Do not change the shared environment
while another lane is using it. This worker made no such changes.

For Windows DLL errors, bootstrap before creating an ORT CUDA session:

```powershell
& $python -c "import torch; import onnxruntime as ort; ort.preload_dlls(); print(ort.get_available_providers())"
```

Match CUDA/cuDNN requirements to the specific ORT wheel, and ensure the Windows Visual C++
runtime is installed. Importing torch or ORT's DLL preload can supply the required DLLs;
listing providers still does not test a session. Follow the
[official ONNX Runtime CUDA compatibility and preload documentation](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
Current documentation distinguishes newer default CUDA 13 wheels from separate CUDA 12
builds, so do not blindly upgrade a working CUDA 12.8 environment.

Missing/incomplete Whisper or Parakeet assets can be fetched explicitly with the existing
public downloader; run one downloader at a time. These commands are suggestions and were
not executed by this worker:

```powershell
& $python scripts/asr_download.py
# Alternative download-only path; do not run both concurrently:
& $python scripts/asr_smoke.py --download-only
```

Do not run transcription by default. Once the lead's GPU lane is available, choose a local
dataset/test clip explicitly with `--audio` on the existing smoke runner, and keep its report
on D:. The doctor itself has no audio/inference mode:

```powershell
& $python scripts/asr_smoke.py --audio D:\contextvoice-data\runs\asr\smoke-source.wav --engines whisper --device cuda --runs 3 --output D:\contextvoice-data\runs\runtime-doctor\whisper-smoke.json
```

That runner loads models and uses the engine-owned GPU lock. Its cold/warm timings are
separate from this lightweight inventory. No inference or latency benchmark was run here.
Ask the app/lead owner to register a `contextvoice doctor` command if desired; the standalone
`python -m contextvoice.doctor` needs no changes to the shared CLI or project metadata.

## Checked environment: 2026-10-12, approximately 18:00 CEST

The shared venv's Python is **3.12.13**. A real lightweight doctor run observed:

- torch and torchaudio **2.11.0+cu128**, CUDA build **12.8**, `cuda_available=true`, one
  **NVIDIA GeForce RTX 3060**, **12,884,377,600 bytes** reported device memory (12 GiB).
- numpy **2.2.6**, faster-whisper **1.2.1**, CTranslate2 **4.8.2**, onnx-asr **0.12.0**,
  transformers **5.19.0**, huggingface-hub **2.2.0**, soundfile **0.14.0**.
- openai-whisper **20250625** is now installed, although it was absent at task assignment.
  This worker did not install it.
- onnxruntime CPU distribution **1.31.0** and GPU distribution **1.24.4** overlap. The imported
  runtime is **1.24.4**, advertising TensorRT, CUDA and CPU execution providers, with DLL
  preload available. An earlier metadata snapshot showed GPU **1.31.0** too; shared-environment
  metadata changed concurrently. These are timestamped observations, not a stable lockfile.
- Whisper large-v3-turbo, Parakeet, Kokoro and the default phonetics HF snapshot have the
  checked nonempty files. No model was loaded; auxiliary/external files remain unvalidated.
- ffmpeg and Ollama executables are on PATH. Their execution, server and Ollama model list
  were not probed. D: had approximately **221 GiB** free during the first run.
- Ledger snapshot: **2,103 rows**, approximately **$0.363371** charged/reserved, one unresolved
  reservation, none stale at that instant. This is shared historical spend; doctor spend is $0.

Offline verification uses injectable package, import, filesystem, disk, clock and executable
probes. It covers missing packages, CPU/GPU availability, Windows paths, incomplete assets,
secret redaction, noisy imports, and stale/corrupt/exhausted budget ledgers:

```powershell
New-Item -ItemType Directory -Force D:\contextvoice-data\runs\runtime-doctor | Out-Null
& $python -m pytest tests/doctor -q --basetemp D:\contextvoice-data\runs\runtime-doctor\pytest-tmp -o cache_dir=D:\contextvoice-data\runs\runtime-doctor\pytest-cache
& $python -m ruff check src/contextvoice/doctor.py tests/doctor --cache-dir D:\contextvoice-data\runs\runtime-doctor\ruff-cache
& $python -m ruff format --check src/contextvoice/doctor.py tests/doctor
```

Final offline verification after rebasing onto main `8c033e6`: **25 passed in 0.15 seconds**;
Ruff lint, formatting and `git diff --check` passed. Console metadata mode and real lightweight
JSON mode both ran successfully; the saved JSON parsed and confirmed the shared interpreter,
CUDA availability and untested inference status. Test scratch, reports and caches are on D:.
There are no new dependencies, paid calls, model downloads, or shared source edits in this lane.
