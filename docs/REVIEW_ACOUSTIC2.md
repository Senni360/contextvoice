# Independent acoustic review, round 2

Lead integration, 18:53 CEST: A1 and A2 are closed by `056257a`, merged in
`469a6cf`. All six independent counterexamples now run as ordinary regressions;
the original observations below remain historical evidence. The ORT installation
order issue remains separately tracked by the isolated runtime-install experiment.

Worker `review-asr-phones2`, branch `w/review-asr-phones2`. Read TEAM and
ARCHITECTURE fully. Changes are limited to the two assigned review test
directories and review reports. Spend **$0**, new dependencies **none**.
No acoustic model was loaded or run, no CUDA job was launched, and the shared
environment was not changed. Native lifetime checks use mocks; real-data
checks read existing prediction artifacts and a local BPE tokenizer.

## Remaining actionable objections

**A1 / high: phonetics failure keeps CUDA tensors past GPU unlock.**
`PhonemeEngine.recognize()` deletes `inputs`, `output`, and `logits` only on
successful conversion. If model inference or CTC decoding raises, its `finally`
offloads model weights and empties the allocator, but active frame locals and
the retained exception traceback still own the input/output tensors. The
workspace-clear hook on `w/phonetics-real` addresses cuBLAS retention and does
not clear these references.

Independent `test_phonetics_failure_frees_tensor_references_before_unlock`
uses tensor-shaped objects with counted allocation/destruction, retains the
caught exception, and checks the count at guard exit. With `--runxfail`,
inference failure leaves **1** tensor and decoding failure **2** tensors at
unlock. Model offload still occurs inside the guard in both cases. This is a
reference-lifetime proof, not a real VRAM measurement. Request an owner fix
that drops native intermediates and unwound backend traceback references
inside the lock before cache/workspace cleanup. A nested helper as used by
the repaired ASR adapters avoids attempting to clear an executing frame.

**A2 / medium robustness: Whisper does not enforce WordHyp probability bounds.**
`float(word.probability)` accepts **-0.1, 1.1, NaN, and infinity**. All four
mocked native results become out-of-contract `WordHyp.prob` values rather
than an explicit metadata error. `test_whisper_rejects_invalid_word_probability`
has four strict xfails; unmasked runs fail because no ValueError is raised.
No invalid confidence was observed in the saved real smoke. Fusion currently
fails closed for invalid probability, but that consumer defense does not
validate the adapter contract or guarantee strict-JSON serialization.

**Environment: version pins do not eliminate shared-file ownership.**
At audit time, CPU distribution metadata was **1.31.0** and GPU metadata
**1.24.4**, sharing **317** installed paths. Hashes of all three shared native
DLL/PYD files matched the GPU wheel RECORD and did not match the CPU wheel
RECORD. Main `4b306a7` now pins both distributions to **1.24.4**; that fixes
version compatibility policy, but both distributions still own the same
import namespace. Verify a fresh install's actual module version and CUDA
provider, and make GPU installation order reproducible or isolate CPU/GPU
environments if needed. This reviewer did not reinstall either wheel.
The [official CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)
list ORT 1.21–1.26 GPU builds with CUDA 12.8/cuDNN 9 and default 1.27+ GPU
builds with CUDA 13. The pinned 1.24.4 is compatible with the supplied CUDA
12.8 family; a provider list alone does not prove a usable native session.

## Verified ASR fixes and interfaces

Rebased onto ASR merge `9098a98`. All **22** restored original integration
cases pass. The original 11 strict xfails have been removed after observed
XPASS and reruns as normal tests. CPU detection tests explicitly mock zero
CTranslate2 CUDA devices/CPU-only ORT and prohibit torch import. Earlier
context containment/redaction/source-cap objections are closed; see the
current update in REVIEW_ASR_CONTEXT.md.

Independent warm-session tests cover both engines: nested same-thread calls
reuse one model; a second thread attempts transcription and remains blocked
until the session exits; its next call loads a fresh model. Both fake backend
destructors execute before guard exit. No real process/GPU contention or
native-thread teardown latency was measured.

Actual cached multilingual Whisper BPE plus faster-whisper 1.2.1's real
`WhisperModel.get_prompt` were used without constructing a model. Sixteen
combinations cover empty/small contexts, duplicate and prefix identifiers,
oversized terms, multilingual terms, a single oversized summary word, literal
special-token strings, and timestamp/no-timestamp prefixes. Combined hint
tokens remain **<=192**, prefix use **<=8**, and **248** speech positions fit
the 448-position decoder. Diagnostics exactly match the complete selected
terms; a following context-free call clears both native hint arguments.

Recorded examples from `cached-evidence-audit.json`: small context **8** hint
tokens/**13** native prompt positions; deduplicated State/StateProvider **12/17**;
oversized 64-term context retains **14** terms using **187/192**; multilingual
64-term context retains **3** terms using **176/181**. This proves bounds and
whole-term selection, not hint quality or downstream transcription accuracy.

Parakeet scores are geometric means of token probabilities, not calibrated
correctness. Negative infinity gives zero; absent confidence uses sentinel
1.0. A last word starting at 0.1 s may end at a 20 s clip boundary, including
silence. Missing alignment remains empty rather than invented. Fusion's
text/WordHyp mismatch check preserves the original text and prevents acoustic
correction using unrelated word timing.

Numerical CTC tests check float32/float64 stable posterior calculation,
blank-separated repeated phones, sparse frame-run times and multicharacter
symbols. Exhaustive whole-span trie search matches pairwise phone_distance
for **39 queries x 39 terms = 1,521** comparisons. Timed substring matching
returns the original PhoneSeq indices for a multicharacter IPA token.
The optional ONNX test injects ORT, validates exact per-chunk normalization
and float32 contiguous feeds, CPU-only provider selection, one cached session,
short-input lazy behavior, timestamps and release, while prohibiting torch
import. It is skipped on current main because the adapter is not merged yet.
Separately, loading only the candidate module source from
`git show w/phonetics-real:src/contextvoice/phonetics/onnx_engine.py` into an
in-memory `contextvoice.phonetics.onnx_engine` module makes the same targeted
test pass: **1 passed in 0.13 s**. This uses mocked ORT, no native session/model
construction, and no filesystem source edits. The candidate is `efccc56`.
Loading that candidate's `engine.py` in memory and rerunning both A1 cases
unmasked reproduces **1/2 live tensors** at unlock (**2 intended failures in
0.23 s**); the newly added workspace cleanup does not close A1.

## Independent saved-evidence audit

`tests/acoustic_review/audit_cached_evidence.py` independently hashes original
WAVs, checks cached phone confidence/finite/order/bounds contracts, compares
raw symbol streams and times, and compares the pinned original/export
vocabularies. Output is exclusively on D: at
`D:\contextvoice-data\runs\review-asr-phones2\cached-evidence-audit.json`.

- Pilot: **30/30** unique WAV hashes valid; **1,848** raw phone runs valid.
- Controls: **12/12** unique WAV hashes valid; **299** raw phone runs valid.
- CPU ONNX/CUDA original-model parity: **10/10** identical raw symbol streams,
  **660** raw runs, **0.000 s** maximum boundary shift. The owner's **661**
  normalized phone units use IPA segmentation and are a different count.
- Vocabulary: all **392** ID/symbol pairs match, blank ID **0**, **16 kHz**.
  Original vocab SHA-256
  `d732ab2456c0c017930001dc9af0b41b3b93d25b2eb9740bf9d925508d7d87d0`;
  export vocab SHA-256
  `3768692b2b3c85b12c0608181dface0544d99e5ead0c76d22c94e8bf97251164`.
  Model-file SHA values are existing publication metadata; this reviewer did
  not rehash the 1.26 GB model weights or rerun recognition.
- Saved ASR smoke: **71** WordHyp entries satisfy finite/bounded metadata and
  timestamps; no n-best or alternatives are fabricated. Whisper diagnostics
  report CUDA/float16; both Parakeet native submodels report CUDA first.

Saved smoke timing is **not a new reviewer measurement**: one synthetic 5 s
clip has Whisper **406.95 ms** warm median/**14,231.07 ms** cold adapter and
Parakeet **70.16 ms** warm/**23,385.10 ms** cold. Hinted calls were **402.29 ms**
and **55.38 ms** respectively; Parakeet explicitly ignores context. These
single context calls are not a randomized paired timing experiment. Cold
adapter timing includes lazy loading, warm timing excludes model initialization,
GPU-lock wait and teardown. Saved phonetics CPU medians are **1,782.92 ms**
pilot and **358.30 ms** controls; cache validation does not remeasure latency.
Human-speech accuracy, final TermFA, cold/warm paired context distributions,
forced-alignment quality, long-chunk boundaries and real failure VRAM remain
unmeasured. Do not generalize synthetic cache retrieval to product accuracy.

## Run and validation

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\review-asr-phones2\src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONIOENCODING='utf-8'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/asr tests/context tests/phonetics tests/fusion tests/integration_review tests/acoustic_review -q -rx -p no:cacheprovider --basetemp=D:\contextvoice-data\runs\review-asr-phones2\pytest-final
& D:\contextvoice-data\venv\Scripts\python.exe tests/acoustic_review/audit_cached_evidence.py
& D:\contextvoice-data\venv\Scripts\python.exe -m ruff check tests/acoustic_review tests/integration_review
& D:\contextvoice-data\venv\Scripts\python.exe -m ruff format --check tests/acoustic_review tests/integration_review
```

Pre-phonetics-merge reviewer tests: **48 passed, 1 skipped, 6 strict xfailed**.
All six new xfails were run unmasked: **1/2 live mocked CUDA tensors at unlock**
and **four missing confidence errors**, with the intended assertions checked.
Final combined run on main **`ddf06fb`**: **276 passed, 2 skipped, 6 strict
xfailed in 3.39 s**. Skips are the existing unprivileged Windows symlink test
and the not-yet-merged ONNX module (separately checked as described above).
Ruff check and format check both pass. Branch changes remain exclusively
within the four assigned paths. No remaining original-review xfails.
