# ASR adapter API

```python
from contextvoice.asr import WhisperEngine, ParakeetEngine
from contextvoice.types import as_mono16k

engine = WhisperEngine()  # or ParakeetEngine(); lazy, default CUDA
result = engine.transcribe(as_mono16k(waveform, sample_rate), ctx=None)
# Transcript(text, words: list[WordHyp], engine, nbest=[], latency_ms)
engine.close()  # idempotent; next call can reload
```

Input is a one-dimensional floating array at 16 kHz. Engines validate shape,
float type and finite samples and make contiguous float32 copies where needed.
They cannot detect a wrong sample rate: the caller must use `as_mono16k`.
Empty input returns an empty Transcript without loading/downloading anything.
Backend imports/downloads happen on first nonempty transcription or `session()`.
There are no LLM calls or paid API dependencies.

## WhisperEngine

Constructor: `WhisperEngine(model="large-v3-turbo", *, device="cuda",
compute_type=None, language="en", beam_size=5, vad_filter=True, model_dir=None,
local_files_only=False, max_context_terms=64, lock_timeout=-1,
backend_factory=None)`. CPU uses int8; CUDA uses float16. Use `language=None`
for automatic language detection. `model` accepts faster-whisper names or a
local CTranslate2 model directory. `model_dir` is the download cache root,
default `D:\contextvoice-data\models\whisper`.
The default turbo model automatically reuses the complete local directory
populated by `asr_download.py`/`asr_smoke.py --download-only`.
`cpu_threads=2` bounds CTranslate2 CPU inference. `device="auto"` lazily resolves
the backend capability and actual CUDA availability before selecting compute
type; CPU-only backends do not import Torch or acquire the GPU lock.

Weighted top terms become deduplicated written-form `hotwords` (1500 characters).
The context summary (500 characters) and terms become `initial_prompt` (2000
characters). Hints are probabilistic; the adapter never rewrites output to force
an identifier. Spoken forms/snippets are not used in this first implementation.
Word confidence is the backend's actual `word.probability`, with its actual
start/end alignment. It is not a calibrated correctness probability.
Before inference, the model tokenizer caps the combined prompt/hotwords at
192 BPE tokens, reserving eight prefix and 248 decoded-speech positions within
Whisper's 448-position window. Small hints keep their existing strings. Large
hints use summary-only initial_prompt (at most 48 tokens), then greedily select
complete terms in weight order for hotwords. Oversized terms are skipped;
identifiers are never clipped mid-term. `engine.hint_diagnostics` records
configured/effective terms and actual token counts; smoke/pilot reports include it.

Public backend call: `WhisperModel.transcribe(audio, language=...,
beam_size=..., temperature=0.0, initial_prompt=..., hotwords=...,
word_timestamps=True, vad_filter=..., condition_on_previous_text=False)`.
The segments generator is consumed inside the GPU lock. Beam search exposes
only the selected transcript; **nbest and word alternatives remain empty**.
No unsupported private decoder hooks or fake alternative scores are used.

Reference: [faster-whisper public implementation](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py).

## ParakeetEngine

Constructor: `ParakeetEngine(model="nemo-parakeet-tdt-0.6b-v3", *,
device="cuda", quantization=None, model_dir=None, chunk_seconds=20.0,
lock_timeout=-1, backend_factory=None)`. Default local model directory:
`D:\contextvoice-data\models\parakeet`. `device="cpu"` explicitly selects
CPU; `device="auto"` resolves available CUDA hardware/providers. CUDA requires onnxruntime-gpu. CUDA
provider availability is checked, but ORT itself may fall back on provider
initialization errors; inspect ORT logs before claiming GPU measurements.
CUDA uses a bounded cuDNN workspace, heuristic convolution selection and
`kSameAsRequested` arena growth. The default maximum-workspace/arena policy
exhausted the RTX 3060 during the first real Parakeet CUDA smoke.
Auto now resolves CPU/CUDA before loading and supplies explicit providers.
Optional `cpu_threads` sets ORT intra-op threads (inter-op is one); the smoke
and pilot scripts use two. The adapter default leaves ORT's thread policy intact.

Public calls: `onnx_asr.load_model(model, path=..., quantization=...,
providers=...).with_timestamps().recognize(audio, sample_rate=16000)`.
The timestamp adapter requests token log probabilities. Token pieces are
joined at whitespace/SentencePiece boundaries. `WordHyp.prob` is
`exp(mean(token_logprobs))`, a geometric mean of emitted token scores;
it is not equivalent to Whisper's word confidence or a calibrated word score.
Token timestamps provide word starts. **Word ends are inferred upper bounds**:
next word onset, or clip/chunk duration for the last word. They can include
silence and should not be treated as measured end alignments.

If metadata is absent, return text with no words; if logprobs alone are absent,
use `prob=1.0` as required by the shared contract (meaning *unavailable*, not
certain). A legacy backend without `with_timestamps` warns and returns text only.
Inconsistent metadata raises ValueError rather than silently truncating it.
The public TDT API has no prompt/hotwords/nbest. Context is accepted for interface
compatibility, ignored with one warning per engine, and `supports_context=False`.
**nbest and alternatives remain empty**. Long audio is split into nonoverlapping
20-second chunks with absolute timestamp offsets; words at boundaries can be cut.

onnx-asr treats an existing model directory as offline. Do not create an empty
directory before first load. After interrupted downloads, repair it with the
download-only command below. Quantized files should use a separate `model_dir`.

References: [official usage](https://github.com/istupakov/onnx-asr/blob/main/docs/usage.md),
[public result types](https://github.com/istupakov/onnx-asr/blob/main/src/onnx_asr/asr.py).

## GPU lifetime and timing

Every GPU model load, inference and release uses `contextvoice.util.gpu_lock()`;
`auto` locks only when resolved to CUDA. Default CUDA calls release the native backend before the
lock exits, including on failure. CPU models cache until `close()`.
Failure cleanup closes Whisper's segment iterator and drops result references.
Backend traceback frames are removed before context-manager exit can retain
them; exception notes preserve their textual stack locations and messages.
For warm latency or a short batch, use `with engine.session(): ...`; the model
remains loaded and the GPU lock remains held until the outer session exits.
Sessions are nestable on the same thread. Methods serialize access per instance.
Never hold a session while waiting for user input or another GPU worker.

`latency_ms` measures model loading (if cold), inference, and output conversion.
It excludes GPU lock wait, validation, and release/garbage collection. Smoke
reports separately include cold wall time, warm samples and RTF.

## Run on Windows

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\asr\src'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/asr -q -o cache_dir=D:\contextvoice-data\runs\asr\pytest-cache --basetemp=D:\contextvoice-data\runs\asr\pytest-tmp
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_download.py
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_smoke.py --download-only
& D:\contextvoice-data\venv\Scripts\python.exe scripts/asr_smoke.py --audio D:\contextvoice-data\runs\asr\smoke-source.wav
```

`asr_download.py` needs only the Python standard library and can run while the
venv installs. It downloads public immutable model revisions, resumes partial
files, checks sizes, and renames completed files atomically. It does not load
secrets. `asr_smoke.py --download-only` is an alternative using huggingface_hub;
run one downloader at a time. Neither downloader allocates a GPU or holds its
lock. Model files, Hugging Face cache, clip, and report live on D:. The smoke
command processes engines sequentially, reports three warm runs, and compares
one contextual call. Use `--engines whisper`/`parakeet` or `--device cpu`.
All unit tests inject fake backends, need no GPU/network/model files, and verify
lock lifetime, lazy loading, confidence/timestamp conversion and fallbacks.
`asr_smoke.py --device cuda --clip-seconds 5 --gpu-complete <D: marker path>`
publishes the completion marker atomically only after both engines return real
speech, CUDA preflight and backend diagnostics pass, and models are released.
Keep `--output` separate: it contains partial/failure diagnostics while running.
`asr_gpu_retry.py --wait-seconds 1200` watches both sync logs and package presence,
waits for active UV sync processes to finish, then launches that gated smoke.
It only reads installation state and performs no installation or model download.

Dependencies already declared by the lead: faster-whisper, onnx-asr[gpu,hub],
onnxruntime-gpu, torch, numpy, python-dotenv, filelock; soundfile and scipy
(via librosa) support the smoke script. No shared-file changes are needed.

## First implementation validation (2026-10-12)

Offline tests run with the lead's fallback Python 3.12 environment:
`D:\contextvoice-data\lead-check-venv\Scripts\python.exe` and worktree
`PYTHONPATH`. Ruff lint and formatting checks pass. No backend packages are
required for these tests. The implementation was rebased onto main `da50a07`.
Result: **30 passed in 0.41 seconds**, including GPU lock lifetime and failure
cleanup tests with fake backends. Pytest cache/temp files were directed to D:.

Real GPU transcription and latency are **not measured**: the initial shared
CUDA/PyTorch sync was still running when the lead requested immediate handoff.
No package installation or changes to that sync were made. A generated Windows
System.Speech clip is available at `D:\contextvoice-data\runs\asr\smoke-source.wav`
(5.7034 seconds, mono 22050 Hz; the smoke runner resamples to 16000 Hz).
Reference: "Rename use state in the authentication provider. Then run the unit tests."
Model downloading was paused for handoff; resume with `scripts/asr_download.py`
before running `scripts/asr_smoke.py`. Partial files are preserved on D:.
