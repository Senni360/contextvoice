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
- Bound combined Whisper prompt/hotwords with the loaded model tokenizer.
  The recovered CPU measurements used 96 tokens per hint. The current policy
  greedily retains complete weighted identifiers under a combined 192-token
  budget, reserving eight prefix positions and 248 decoded-speech positions;
  large hints remove duplicated hotwords from initial_prompt. The previous
  pilot crashed with `No position encodings ... position 448`; it produced no
  completed pilot results and is not counted as a measurement.
- Smoke and pilot use at most two native CPU inference threads.

Offline validation: **51 passed, 14 deselected in 2.13 s** (43 owned ASR
tests plus eight applicable independent review checks, run with `--runxfail`).
Other component review tests were excluded. Ruff lint and format checks pass.
Review files were not modified.

## New CPU measurements

All new real inference uses explicit native thread limits of two, with the
fallback Python 3.12 environment. These runs overlap other CPU/disk work;
latencies are development-machine observations under uncontrolled contention.

Parakeet TDT 0.6B v3, same first 5.000 s clip:
`D:\contextvoice-data\runs\asr-gpu\cpu-parakeet-5s-retry.json`.
Actual encoder and decoder providers are both CPUExecutionProvider.
Cold adapter latency: 87,252.37 ms; cold wall: 87,252.62 ms.
Three warm samples: 1,168.21 / 990.91 / 1,159.26 ms; median: **1,159.26 ms**,
RTF **0.2319**. Text: `Rename Use State in the authentication provider.
Then run the unit tests.` Context is unsupported and produces its documented
warning. Model was released at session exit.

Whisper paired pilot: first two manifest records `synth-zod-0000` and
`synth-zod-0001`, total 14.3787 s, five target identifiers. Snapshot of the
selected manifest records is embedded in
`D:\contextvoice-data\runs\asr-gpu\cpu-whisper-pilot-retry.json`.
Actual CPU/int8_float32; model load: 60,042.35 ms; one unmeasured warm-up.

- No context: **1/5** target hits, WER **0.2857**, TermFA/utterance **0**;
  inference 53.6912 s, aggregate RTF **3.7341**.
- Hints: **5/5** target hits, WER **0.0000**, TermFA/utterance **0**;
  inference 67.2430 s, aggregate RTF **4.6766**.
- Record 0000 (8.192 s): 34,918.40 ms plain / 35,251.05 ms hinted.
- Record 0001 (6.1867 s): 18,772.84 ms plain / 31,991.93 ms hinted.

Plain used `Z4 schema`, `infer input`, `infer output`, and `compile child`;
hints recovered `z4Schema`, `InferInput`, `InferOutput`, and `compileChild`.
Both conditions recovered `index.ts`. These two selected synthetic utterances
are a functional pilot, not evidence of representative accuracy improvement.

The GPU completion gate has independent offline tests that reject CPU,
incomplete, failed, fallback, empty-text, missing-warm-sample and unreleased
results. Session failure regressions additionally retain the caught exception
and prove native destruction happens under the guard. Latest owned test run:
**61 passed in 0.82 s**.

Parakeet on the identical two coding pilot records:
`D:\contextvoice-data\runs\asr-gpu\cpu-parakeet-pilot-retry.json`.
CPU encoder/decoder providers; load: 27,127.09 ms. Plain and context calls both
recover **1/5** terms, WER **0.2857**, TermFA/utterance **0**. Context calls
produce identical text: the public backend does not support hints. Plain
aggregate inference: 1.9425 s (RTF **0.1351**); context calls: 2.1349 s (RTF
**0.1485**). Record 0000: 1,109.01 / 1,257.16 ms; record 0001:
833.45 / 877.75 ms. Differences in timing are measurement variability.

Whisper negative-control pair:
`D:\contextvoice-data\runs\asr-gpu\cpu-whisper-controls-retry.json`.
First clean/noisy pair in `coding-controls/manifest.project.jsonl`, each
2.0907 s, both reference `The small cloud moved across the sky.` No coding
target terms; project hints include Claude/Cloudflare. Both conditions on both
clips preserve the reference exactly: WER **0**, TermFA/utterance **0**.
Load: 6,610.57 ms. Clean plain/hinted: 23,331.55 / 23,525.03 ms; noisy:
21,794.07 / 22,458.63 ms. Aggregate RTF plain **10.7921**, hinted **10.9973**.
This single matched pair does not establish a general false-alarm rate.

Full Parakeet coding-control run:
`D:\contextvoice-data\runs\asr-gpu\cpu-parakeet-controls-retry.json`.
All **250 clips**, **125 distinct clean/noisy pairs**, 605.7873 s audio.
200 clips have no target identifiers; 50 clips have one coding target each.
The selected cohort is embedded in the report. Load: 9,744.69 ms; explicit CPU
encoder/decoder providers, two inference threads, one warm-up.

- Plain and context calls give identical text on **250/250** clips.
- Both: WER **0.05029**, exact target hits **0/50**, TermFA/utterance **0**.
- Plain inference: 102.8893 s, aggregate RTF **0.16984**.
- Context-call inference: 102.1833 s, aggregate RTF **0.16868**.

This reports strict written-form identifier scoring: ordinary `use state`
does not count as `useState`. Unsupported context cannot fix that spelling.
Zero measured TermFA is limited to the supplied context's exact written terms;
it does not prove absence of all semantic hallucinations. Synthetic voices,
selected categories and a single hardware run limit generalization.

Final applicable offline review run: **69 passed, 14 deselected in 1.84 s**
(61 owned tests plus eight independent checks). Ruff lint and formatting pass.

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

At **17:45 CEST**, the replacement log reports `Downloaded torch` and
`Prepared 2 packages in 29m 05s`. Sync PID 35332 is still finishing installation;
the temporary extraction directory has disappeared, but the shared Torch module
is not yet present. The read-only readiness runner will begin the GPU smokes
after sync exits and all required shared package modules exist.

## Complete-term hint budget and native tokenizer verification

Following the baseline owner's positional-448 failures at `max_context_terms=64`,
the final selector budgets **actual BPE tokens** using the loaded backend tokenizer.
Small prompt/hotword strings remain unchanged when their combined count fits.
Large hints use a summary-only prompt capped at 48 tokens, then greedily select
complete terms in weight order within the remaining combined 192-token budget.
Oversized identifiers are skipped rather than truncated. Each individual hint
also remains below faster-whisper's independent 223-token clipping threshold.
The shared Transcript schema is unchanged. `engine.hint_diagnostics` and the
smoke/pilot reports expose configured/effective term lists and token counts.

Offline regression covers 64 weighted identifiers, a very long identifier,
summary pressure, complete-term retention, and preservation of small API strings.
Final owned shared-environment test run: **61 passed in 0.76 s**; applicable
independent review plus owned tests: **69 passed, 14 deselected in 1.40 s**.

Real locally cached tokenizer check (no model inference, no network):
`D:\contextvoice-data\runs\asr-gpu\native-tokenizer-budget.json`.
All ten pilot contexts fit the budget. Configured/effective terms and combined
tokens: Click 64/30/192; Express 26/26/126; FastAPI 64/27/191; Flask 64/29/191;
Pydantic 64/41/192; Pytest 64/33/191; Requests 64/30/192; Rich 64/33/192;
Vite 64/43/191; Zod 64/44/190. These are token-budget checks, not accuracy scores.
Earlier Whisper CPU accuracy measurements above used the recovered per-string
policy; they should not be presented as measurements of the final selection policy.

## Shared CUDA environment repair

Shared sync finished successfully without this worker restarting/killing it.
Torch **2.11.0+cu128**, `torch.cuda.is_available() == True`. Initial CUDA smoke
correctly stopped at preflight: installed ORT exposed only Azure/CPU despite
both `onnxruntime` and `onnxruntime-gpu` **1.31.0** distributions being installed.
The same-version GPU distribution was reinstalled after sync completion using
`uv pip install --no-deps --reinstall-package onnxruntime-gpu onnxruntime-gpu==1.31.0`
against the shared interpreter, with D: cache and copy linking. No new dependency
or shared source-file change was made. Lead should resolve the dual-distribution
collision in dependency policy so a future sync cannot overwrite CUDA again.
The dual-engine CUDA smoke was restarted after repair; its results follow when complete.

## Reproduction

Set `PYTHONPATH` to this worktree's `src`; set OMP/MKL/OpenBLAS thread counts
to two, `HF_HUB_OFFLINE=1`, `UV_CACHE_DIR=D:\contextvoice-data\venv-cache`,
`UV_LINK_MODE=copy`. Use the fallback Python for CPU while shared sync is pending.

```powershell
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/asr_pilot.py --limit 2 --output D:\contextvoice-data\runs\asr-gpu\cpu-whisper-pilot-retry.json
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_smoke.py --device cuda --clip-seconds 5 --output D:\contextvoice-data\runs\asr-gpu\gpu-smoke-retry.json --gpu-complete D:\contextvoice-data\runs\asr-gpu\gpu-complete.json
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/asr_gpu_retry.py --wait-seconds 1200
```

Warm inference runs inside `engine.session()`, which holds `util.gpu_lock()`
through loading, the batch, and native backend release. Cold timings include
model loading; warm adapter timings exclude GPU lock wait and release.
