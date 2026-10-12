# ASR measurements — 2026-10-12

Worker: `asr-gpu-retry`, branch `w/asr-gpu-retry`. No LLM calls or paid API
usage. All models, audio, reports and pytest temporary files are on D:.

## Recovered real CPU smoke

Previous worker `asr-gpu` left a successful Whisper large-v3-turbo report:
`D:\contextvoice-data\runs\asr-gpu\cpu-whisper-5s.json`.
Input: first 5.000 s of the Windows System.Speech clip
`D:\contextvoice-data\runs\asr\smoke-source.wav`, resampled to mono float32 16 kHz.
Backend: faster-whisper 1.2.1, CTranslate2 4.8.2; actual CPU/int8_float32.
Torch was absent. OS caches and competing workers were uncontrolled.

- Cold adapter latency: 51,453.05 ms; cold wall: 51,453.22 ms.
- Three warm samples: 11,052.92 / 10,483.02 / 10,672.86 ms.
- Warm median: 10,672.86 ms; real-time factor: 2.1346.
- Unhinted: `Rename useState in the Authentication Provider Then run the unit tests`.
- Hinted: `Rename useState in the AuthProvider Then run the unit tests`.

This is a smoke check, not accuracy evidence from a representative cohort.
The old report does not record an explicit CTranslate2 thread count; new
measurements cap native CPU inference at two threads.

## Recovery and fixes

Recovered previous commit `26d77f9` as `daa86f0`, plus useful owned changes
from its uncommitted diff. The old worktree was inspected read-only.

- Resolve `auto` before GPU locking and CPU-compatible compute selection.
  CPU-only backend capability paths avoid Torch; auto-CPU caches normally.
- Close Whisper iterators and release backend-bearing result locals on failure.
  Python 3.12 generator closure cells can survive `traceback.clear_frames()`;
  remove backend traceback frames before contextlib copies them on guard exit,
  retaining stack locations as exception notes. Parakeet also drops result locals.
- Bound combined Whisper prompt/hotwords with the loaded model tokenizer:
  96 tokens each, leaving room within the 448-position decoder. The previous
  pilot crashed with `No position encodings ... position 448`; it produced no
  completed pilot results and is not counted as a measurement.
- Smoke and pilot use at most two native CPU inference threads.

Offline validation: **51 passed, 14 deselected in 2.13 s** (43 owned ASR
tests plus eight applicable independent review checks, run with `--runxfail`).
Other component review tests were excluded. Ruff lint and format checks pass.
Review files were not modified.

## GPU lane status at 17:31 CEST

Both downloads are complete and their recorded file sizes are available under
`models/whisper/large-v3-turbo/contextvoice-download.json` and
`models/parakeet/contextvoice-download.json`. Whisper revision:
`0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf`; Parakeet revision:
`8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce`.
Parakeet external encoder weights: 2,435,420,160 bytes; no ASR downloader runs.

The shared CUDA environment is still installing: existing `uv sync` process
35332, `D:\contextvoice-data\runs\uv-sync2.log` says `Downloading torch (2.6GiB)`.
Torch is not yet present in the shared environment. Neither the sync nor the
environment was changed. **GPU latency is not measured yet.** The completion
marker is deliberately absent until both engines genuinely pass CUDA smoke.

## Reproduction

Set `PYTHONPATH` to this worktree's `src`; set OMP/MKL/OpenBLAS thread counts
to two, `HF_HUB_OFFLINE=1`, `UV_CACHE_DIR=D:\contextvoice-data\venv-cache`,
`UV_LINK_MODE=copy`. Use the fallback Python for CPU while shared sync is pending.

```powershell
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/asr_pilot.py --limit 2 --output D:\contextvoice-data\runs\asr-gpu\cpu-whisper-pilot-retry.json
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_smoke.py --device cuda --clip-seconds 5 --output D:\contextvoice-data\runs\asr-gpu\gpu-smoke.json
```

Warm inference runs inside `engine.session()`, which holds `util.gpu_lock()`
through loading, the batch, and native backend release. Cold timings include
model loading; warm adapter timings exclude GPU lock wait and release.
