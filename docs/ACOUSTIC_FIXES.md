# Acoustic failure cleanup and confidence validation

Worker `acoustic-fixes`, branch `w/acoustic-fixes`, starting at phonetics
merge `d13e876`. Independent findings: `w/review-asr-phones2` report
`docs/REVIEW_ACOUSTIC2.md`, objections A1 and A2. Review files remain read-only.

## Changes

- **A1:** `PhonemeEngine` performs model transfer, feature extraction,
  inference and CTC decoding in an inner `_recognize` method. If any step
  raises, that method and backend frames unwind before the outer handler
  clears their locals. Cleanup visits both exception cause and context with
  cycle protection. Stack locations are preserved in exception notes; old
  traceback objects are detached because Python 3.12 generator closure cells
  can retain native tensors even after `traceback.clear_frames`. Exception
  types, messages and chains remain available to callers. Model offload,
  cuBLAS workspace cleanup, collection and allocator cleanup follow while
  the GPU guard is still held. Successful CTC output and chunk offsets use
  the same decoding path as before.
- **A2:** Whisper converts word confidence to a float, requires a finite
  value in inclusive `[0, 1]`, and raises `ValueError` on invalid metadata.
  Valid probabilities retain their native values. Existing stream closure
  and backend destruction still occur under the guard when validation fails.

## Offline verification

Before implementation, all six independent strict xfails failed with
`--runxfail`: one/two tensor-shaped allocations survived unlock for model/CTC
failures, and all four invalid Whisper probabilities were accepted. After
implementation, the same six cases pass unmasked (**6 passed in 0.25 s**).

The combined owned and independent suites pass **154 tests in 3.34 s** with
`--runxfail`, including all existing ASR/phonetics tests and all independent
`tests/acoustic_review` pytest cases. No xfails or skips remain in this run.
Sixteen new owner cases check transfer/inference/conversion/CTC failure,
chained exceptions, generator closure retention, interruption, success across
two chunks, invalid confidence cleanup and valid confidence boundaries.
Mocked tensor counts are zero at model offload, workspace cleanup, allocator
cleanup and guard exit, even when the caller retains the exception.

After rebasing onto main `0a43eaa`, the final combined rerun passes **154 tests
in 4.86 s**. The branch contains only the five owned implementation, test and
report files; the worktree is clean.

Ruff check and format check pass across both owned source and test directories
(24 Python files). Run from this worktree:

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/acoustic-fixes/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:RUFF_CACHE_DIR='D:/contextvoice-data/runs/acoustic-fixes/ruff-cache'
New-Item -ItemType Directory -Force D:/contextvoice-data/runs/acoustic-fixes | Out-Null
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/asr tests/phonetics C:/Users/senni/contextvoice-wt/review-asr-phones2/tests/acoustic_review --runxfail -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/acoustic-fixes/pytest-final
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check src/contextvoice/asr src/contextvoice/phonetics tests/asr tests/phonetics
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff format --check src/contextvoice/asr src/contextvoice/phonetics tests/asr tests/phonetics
```

## Evidence and limits

These are reference-lifetime checks with mocks, not new real GPU/VRAM or
accuracy measurements. No acoustic models were loaded, no CUDA job ran, no
dependencies were installed and spend was **$0**. Shared files, ORT
installations and independent review tests were not changed. No shared-file
change is requested.

The existing `D:/contextvoice-data/runs/phonetics-real` predictions and
independent saved-evidence audit were left untouched. Their measured real
phone recognition, vocabulary and CPU/CUDA parity evidence remains separate
from this failure-path fix; no claim of newly measured latency or accuracy is
made here. A real model failure VRAM measurement remains unmeasured.
