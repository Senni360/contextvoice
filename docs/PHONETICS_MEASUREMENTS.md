# Windows phonetics measurements

Worker: `phonetics-real`, branch `w/phonetics-real`. Measured 2026-10-12 on
Windows 11 build 26200, Python 3.12.13. All artifacts are under
`D:\contextvoice-data\runs\phonetics-real`; no paid calls or added dependencies.

## Checkpoint

`scripts/phonetics_download.py` precached
`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, pinned revision
`2c733782da5604684829819a5eb744c193fe9398`, with Hugging Face libraries in the
lead-check environment. Download completed in **136.66 s**, **1,263,542,329 bytes**
including six checkpoint/config/tokenizer files. It imports no torch. State,
sizes and local snapshot path are in `download.json`. The checkpoint is on D:
under `models/phonetics`, and acoustic measurements load the local path with
`local_files_only=True`.

## Real bundled G2P and search scaling

Run `scripts/phonetics_measure_lexicon.py` using the lead-check environment.
The script collects up to 2,000 terms per repository from the ten public clones
on D:, deduplicates written terms, shuffles with seed 42 and keeps 5,000.
`lexicon-terms.json` freezes the exact pool. Only repository context contributes
terms; no utterance references are consulted.

Versions: phonemizer **3.4.0**, espeakng-loader **0.2.4**, NumPy **2.2.6**.
Actual wheel-bundled Windows eSpeak DLL initialization: **655.38 ms** in the
final run (**413.44 ms** in the initial run).
Subsequent 4,999 uncached G2P calls bypass the Python cache: median **0.1094 ms**,
p95 **0.2260 ms**, total **633.79 ms**. Cached pass over all 5,000 terms:
median **0.0002 ms**, p95 **0.0004 ms**, total **1.34 ms**. Distinct written
terms can share spoken forms; bypassing the cache keeps uncached timing honest.

Search builds a lexicon from the primary precomputed IPA. Twenty fixed queries
(seed 43) sample the smallest 100-term set and are reused at every scale.
Whole-span queries are exact G2P; substring queries surround the same IPA with
G2P of “please rename” and “in the provider”. They are controlled phone
queries, **not acoustic recognition accuracy**.

| Terms | Build ms | Whole median / p95 ms | Substring median / p95 ms | Whole top-1 / top-5 | Substring top-1 / top-5 |
|---:|---:|---:|---:|---:|---:|
| 100 | 3.24 | 2.95 / 7.78 | 9.53 / 11.61 | 20/20 / 20/20 | 20/20 / 20/20 |
| 1,000 | 45.96 | 20.18 / 49.19 | 71.38 / 105.23 | 20/20 / 20/20 | 14/20 / 20/20 |
| 5,000 | 286.05 | 97.26 / 215.20 | 286.74 / 352.46 | 19/20 / 20/20 | 0/20 / 6/20 |

An owned runtime optimization removes three transient tuples per substring DP
cell and omits unnecessary whole-span path tracking while preserving tie
ordering. Before/after at 1,000 terms: whole median **36.20 -> 20.18 ms** and
substring **124.79 -> 71.38 ms**. At 5,000 terms: **136.58 -> 97.26 ms** and
**488.32 -> 286.74 ms** respectively. Top-1/top-5 counts are unchanged at every
scale. Independent exhaustive nonempty-span comparisons validate distances
and returned spans. Baseline JSON is retained as `lexicon-measurements-before.json`;
the final figures above are in `lexicon-measurements.json`.

At large lexicon sizes, short exact substrings/homophones crowd out the intended
term in global top-k. Relevance breaks acoustic-distance ties; the current
search does not penalize short incidental matches. Restricting search to ASR
word windows or smaller context sets is appropriate for fusion; these figures
do not establish final transcript TermAcc. Measurements were made during other
sprint activity, not on an idle isolated machine.

## Acoustic pilot runner and diagnostic policy

`scripts/phonetics_pilot.py` defaults to CPU, four torch intra-op threads, one
inter-op thread, local cached weights, and all 30 Kokoro coding-pilot clips.
CUDA is rejected until `runs/asr-gpu/gpu-complete.json` exists. Every engine CUDA
call already acquires the shared GPU lock and frees VRAM before releasing it.

Artifacts in `<device>/phones/<id>.json` contain model-emitted IPA tokens,
CTC frame-run start/end/confidence, duration, model ID/revision, the full model
and inference configuration, encoded-WAV SHA-256, configuration SHA-256, and
explicit audio-load/phonetics stage latencies, with no reference text or target
terms. They are serialized before context matching.
`<device>/matches/` contains matches generated exclusively from acoustic phones
and the existing context JSON; references are then consulted separately under
`<device>/diagnostics/`. A repeated first clip measures warm inference separately
from initial model loading. Audio loading/resampling and lexicon building are
outside acoustic latency. Search latency is measured separately.

Diagnostic PER uses unit-cost token Levenshtein S/D/I divided by the number of
reference phones, with the same IPA segmentation on both sides. Report both
strict normalized IPA and an optional version removing only length marks.
Reference IPA comes from bundled eSpeak on `manifest.spoken`; it is diagnostic
and is **not human-annotated phone truth**, and never enters candidate generation.
Timing checks establish finite, ordered, non-overlapping frame runs within the
audio and valid probabilities, not forced-alignment accuracy. Candidate top-20
target recall is a diagnostic retrieval measure, not final TermAcc or TermFA.

During the initial CPU measurements the shared CUDA torch environment was
still installing; no fallback torch was added. Per the lead's
GPU schedule, ASR runs first, followed by a 10-clip phonetics CUDA smoke.
After successful CUDA completion and model cleanup, the runner writes
`runs/phonetics-real/gpu-complete.json` so heavy baseline GPU batches can start.
It refuses to publish a CUDA handoff after fewer than five clips.

## Real CPU acoustic measurements: FP32 ONNX

To obtain real acoustic results without installing fallback torch, the optional
`OnnxPhonemeEngine` loads the local FP32 community export using
`CPUExecutionProvider` only. It emits the same `PhoneSeq` contract and uses the
shared CTC decoding, 20 ms stride and per-chunk zero-mean/unit-variance
normalization. Constructor/imports are lazy. No CUDA or paid service is used.

Source: [ONNX export model card](https://huggingface.co/iwillsolvehardestproblem/wav2vec2-xlsr-53-espeak-cv-ft-onnx),
Apache-2.0, published as a format conversion of the Facebook base model.
Pinned export revision: `1bc86aec48933fdced56df9e16bc132152d208e8`.
Downloaded **1,263,805,388 bytes** (FP32 ONNX, vocabulary and export metadata)
in **168.86 s**. No int8 model was used. The export's parity metadata includes
a zero-phone synthetic comparison, so this worker makes **no Torch parity
claim** from that metadata. Actual-speech parity was verified independently below.

Measured with ONNX Runtime **1.31.0**, four intra-op threads and one inter-op
thread, on all **30** existing Kokoro pilot clips across ten repositories.
The manifest SHA-256 is
`00ee2a04558eefa00f2b302ffe927c637c856212315aa91e10143e935345b0f0`.
Clips are mono 16 kHz, **3.029–8.320 s**; none crosses a chunk boundary.

| Measurement | Actual result |
|---|---:|
| Audio duration | 161.323 s |
| Cold first clip, including ONNX session/model initialization | 28,725.46 ms |
| Warm acoustic median / p95 / max | 1,782.92 / 2,781.78 / 3,411.72 ms |
| Sum warm acoustic inference | 53.393 s |
| Aggregate RTF / median clip RTF | 0.331 / 0.323 |
| Strict diagnostic PER | 226 / 1,860 = **12.15%** |
| PER ignoring only length marks | 224 / 1,860 = **12.04%** |
| Strict edits: substitutions / deletions / insertions | 144 / 46 / 36 |
| Model/reference normalized phone units | 1,850 / 1,860 |
| Timing-valid clips | **30 / 30** |
| Context search median / p95 / max | 27.52 / 46.30 / 80.54 ms |
| Target-term retrieval at top 20 | **49 / 49** |

First clip sanity inspection: the 8.192-second Zod utterance emits 80 phone
runs, within 0.040–8.000 seconds, run lengths 20–40 ms, with 20.5% nonblank
coverage. The reference has 82 normalized units; there are 8 substitutions,
3 deletions and 1 insertion. Observed disagreements include rhotic/vowel
representations, e.g. reference `ɜː ɹ` versus acoustic `ɚ`, as well as repeated
consonants. The acoustic output is recognizably the spoken coding sentence;
CTC's sparse frame runs are **not phoneme duration alignments**.

All 30 usable predictions are in `cpu-onnx/phones/<id>.json`, with matching
diagnostics and context candidates in separate directories. `cpu-onnx/summary.json`
contains aggregate measurements. CPU completion does **not** publish the GPU
handoff marker. At the CPU-only milestone, GPU latency and Torch/ONNX parity
were pending; the subsequent native measurements are below. Human-speech
accuracy and final-transcript negative-control false alarms remain unmeasured.

## Published caches and real controls subset

`scripts/phonetics_publish.py` verifies each WAV SHA-256, adds the actual model
file SHA-256, and checks the community vocabulary against the original pinned
Facebook checkpoint: all **392 token IDs and symbols match exactly**, blank ID
0, sample rate 16 kHz. It publishes root-level caches and indexes for discovery:

- `pilot-phones.jsonl`: **30 actual recognized pilot clips**, with
  `pilot-phones.index.json` pointing to individual prediction JSONs.
- `controls-phones.jsonl`: **12 actual recognized controls**, the first six
  clean/noisy pairs from `coding-controls/manifest.jsonl`, with a separate index.
- `acoustic-cpu-ready.json`: CPU readiness and cache pointers, separate from
  `gpu-complete.json`; `progress.md` distinguishes real audio from fixture checks.

These are under `D:\contextvoice-data\runs\phonetics-real`; the explicitly
requested `D:\runs\phonetics-real` location also receives progress/status and
copies of the consolidated JSONL/index files. Decoder/fusion can consume the
same acoustic cache against each of the four controls context manifests:
recognition itself uses audio only, and the stored `phones` do not depend on
context or references. Existing context candidates are separate artifacts.

Controls FP32 ONNX CPU measurement: **12 clips**, **26.240 s** audio, **4.388 s**
warm acoustic inference, median **358.30 ms**, p95 **488.43 ms**, aggregate RTF
**0.167**. Diagnostic PER: **31/298 = 10.40%** (20 S / 5 D / 6 I). All **12/12**
timing checks pass. These controls have no target terms; phonetic candidates
are not final transcript insertions and **TermFA has not been measured**.
Individual outputs and separate reference diagnostics are in `controls-cpu-onnx`.

`scripts/phonetics_compare.py` pairs saved backend predictions by utterance ID
and verifies equal encoded-audio SHA-256 before comparing token streams and
boundaries. It uses no text/reference IPA. A self-check over the 30 completed
CPU files reports 30/30 identical streams and zero edits; this verifies the
artifact reader, not cross-runtime parity. Once CUDA outputs exist, run the
default comparison to write `onnx-torch-parity.json`.

## Native PyTorch CPU smoke after environment readiness

The completed shared environment (torch **2.11.0+cu128**, transformers **5.19.0**)
recognized the full first 8.192-second pilot clip using the original pinned
checkpoint with `device=cpu`. Warm inference: **1,832.22 ms**, RTF **0.224**;
cold first call: **124,622.07 ms**, including lazy imports/model initialization
in the newly installed, busy environment. Diagnostic PER is **12/82 = 14.63%**,
timing check passes, and all four target terms are retrieved at top 20.
Artifacts: `cpu-torch-smoke/phones/synth-zod-0000.json` and its run summary.

Real-audio CPU parity against ONNX: **1/1 identical 80-token stream**, **0 edits**,
and **0 ms** maximum CTC boundary difference, with the same verified WAV SHA-256.
This is actual recognized speech, not the separate cache self-check, and is
saved as `onnx-torch-cpu-parity.json`. One clip establishes limited parity
evidence, not a general equivalence guarantee. CUDA awaited the ASR gate at that point.
Shared-environment offline validation: **128 passed, 2.48 s**.

## Native CUDA smoke, runtime cleanup fix and completed handoff

Started only after inspecting ASR's successful two-engine CUDA completion flag.
The original pinned Facebook checkpoint recognized **10 real pilot clips**;
all ten outputs remain under `cuda/phones`, also consolidated into
`gpu-pilot-phones.jsonl`. Original run: warm median **935.69 ms**, p95
**2,386.73 ms**, aggregate RTF **0.200**, diagnostic PER **76/668 = 11.38%**,
all **10/10** timing checks valid, **22/22** target terms retrieved at top 20.

The initial strict handoff guard correctly refused to publish a flag when
PyTorch retained **9,568,256 bytes** of CUDA runtime workspace after model
offload/close. The process then exited, releasing its CUDA context. This was
cuBLAS workspace retention rather than surviving model weights. The owned
engine now calls the available, version-guarded
`torch._C._cuda_clearCublasWorkspaces()` inside the GPU lock before GC and
`empty_cache`, including error cleanup. A real matrix-multiply probe confirmed
workspace allocation **8,519,680 -> 0 bytes**; offline tests verify the hook
runs under the lock on both success and failure.

The corrected engine passed a **five-clip actual CUDA retry**:

- **33.920 s** audio; warm median **587.57 ms**, p95 **790.35 ms**, max **801.51 ms**.
- Cold first call **8,649.32 ms**; aggregate warm RTF **0.0973**.
- Diagnostic PER **41/366 = 11.20%**, all **5/5** timing checks valid.
- Peak allocated **1,458,902,016 bytes**; allocated and reserved after close
  both **0 bytes**.

The successful retry wrote `gpu-complete.json`, pointing to
`cuda-cleanup-retry/summary.json` and its five prediction files. The GPU lane
is released for baseline heavy batches. A completion pointer is also mirrored
at the explicitly requested `D:\runs\phonetics-real` location. The first ten
recognized outputs are preserved despite the initial workspace-guard failure.

Real CUDA/ONNX comparison, verified matching WAV hashes: **10/10 identical
token streams**, **0 edits / 661 normalized phone units**, in
`onnx-torch-parity.json`. These are actual speech results, not the self-check.
Final validation in shared Python: **128 passed, 1.38 s**, Ruff check passed.

## Reproduce

```powershell
Set-Location C:\Users\senni\contextvoice-wt\phonetics-real
$env:PYTHONPATH = "$PWD\src"
$phoneticsPython = 'D:\contextvoice-data\lead-check-venv\Scripts\python.exe'
& $phoneticsPython scripts/phonetics_download.py
& $phoneticsPython scripts/phonetics_measure_lexicon.py
& $phoneticsPython -m pytest tests/phonetics -q
& $phoneticsPython scripts/phonetics_download.py --backend onnx
& $phoneticsPython scripts/phonetics_pilot.py --backend onnx --device cpu --limit 30
& $phoneticsPython scripts/phonetics_publish.py
& $phoneticsPython scripts/phonetics_pilot.py --backend onnx --dataset D:\contextvoice-data\datasets\coding-controls --run-name controls-cpu-onnx --limit 12
& $phoneticsPython scripts/phonetics_publish.py --kind controls --run D:\contextvoice-data\runs\phonetics-real\controls-cpu-onnx
# Once shared torch is ready; CPU does not require opening the CUDA gate:
$phoneticsPython = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $phoneticsPython scripts/phonetics_pilot.py --device cpu --limit 30
# Once the ASR completion gate exists:
& $phoneticsPython scripts/phonetics_pilot.py --device cuda --limit 10
```

Offline tests: **128 passed, 2.62 s** across phonetics and merged fusion;
Ruff check/format passed. Added meaningful
PER S/D/I, length normalization, timing-sanity, local-only loader/G2P and
exhaustive substring alignment, ONNX normalization/CPU-provider/lazy-loading,
and end-to-end prediction/reference separation tests. Runtime CTC fixes
discard word delimiters/whitespace and reject nonfinite stride/duration. No
changes to shared contracts, configuration, dependencies or main.
