# Matched clean/noise ablation

The noise worker replays actual cached ASR hypotheses and recognized acoustic
phones on the same controls utterances in both conditions. It performs no ASR,
phone recognition, GPU work, paid calls or downloads. Source caches are read-only.
All generated artifacts and test temporary files go to `D:/runs/noise-ablation`.
Measured results are in [results/NOISE_ABLATION.md](results/NOISE_ABLATION.md).

The requested short dataset and Python paths do not exist on this machine. The
verified paths are `D:/contextvoice-data/datasets/coding-controls` and
`D:/contextvoice-data/venv/Scripts/python.exe`. The phone handoff is available at
`D:/runs/phonetics-real/controls-phones.jsonl`. Python imports the worker's own
`src` through `PYTHONPATH`; the frozen fusion implementation is loaded separately
from its read-only package directory and all its Python files are hashed.

## Run the offline protocol

```powershell
Set-Location C:/Users/senni/contextvoice-wt/noise-ablation
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$noisePython = 'D:/contextvoice-data/venv/Scripts/python.exe'
$noiseAsr = 'D:/contextvoice-data/runs/asr-gpu/cpu-parakeet-controls-retry.json'
$noisePhones = 'D:/runs/phonetics-real/controls-phones.jsonl'
$noiseFusion = 'C:/Users/senni/contextvoice-wt/fusion-calibration/src/contextvoice/fusion'
& $noisePython scripts/noise_protocol.py --asr $noiseAsr --phones $noisePhones
& $noisePython scripts/noise_replay.py --asr $noiseAsr --phones $noisePhones --fusion-source $noiseFusion
& $noisePython scripts/noise_scan.py --asr $noiseAsr --phones $noisePhones --fusion-source $noiseFusion
& $noisePython scripts/noise_diagnostics.py --phones $noisePhones
& $noisePython -m pytest tests/noise_ablation -q -o cache_dir=D:/runs/noise-ablation/pytest-cache --basetemp=D:/runs/noise-ablation/pytest-final
& $noisePython -m ruff check scripts/noise_*.py tests/noise_ablation
```

This branch predates conservative fusion. Until the lead merges that worker,
`--fusion-source` must point to the real calibrated package as above; unsupported
policy fields fail explicitly. After merge, use `--fusion-source src/contextvoice/fusion`.
The frozen policy is `D:/contextvoice-data/runs/fusion-calibration/frozen-dev-v2.json`.
The loader checks its DEV phase, manifest hash, project context hash, conservative
mode and ambiguous `use state` / `click house` forms. No settings are inferred
from current TEST results.

ASR input accepts the actual ASR retry JSON (`records[].no_context.transcript`),
baseline JSONL (`base_transcript`), or text-only controls JSONL. `none` maps to
plain ASR. `--source-variant` selects a branch; never pool hypotheses from distinct
engines or hint conditions. `--output` names a new directory on D: when comparing
engines. Text-only caches never gain invented timestamps or probabilities.

## Scoring and coverage

The protocol verifies all WAV hashes, unique IDs, clean/noise siblings, identical
pair truth/voice/speed/family/split/source, and disjoint template families between
DEV and TEST. Acoustic caches require matching WAV hashes and recognizer model,
revision and weights hashes. ASR producer waveform hashes are verified when
available; their absence is retained explicitly rather than retroactively
asserting producer integrity.

Only the cached transcript, independently authored project context and real
recognized phones cross the `pipeline()` boundary. Producer reference and metrics
fields are discarded on input. All inference finishes before reference scoring.
The scorer uses written-reference WER, exact case-sensitive target hits, and the
same fixed project plus garden inventory in every method. False insertions count
distinct terms per clip; negatives have their own denominator. Per-row artifacts
retain failure reasons, missed terms, false terms, candidate support, confidence,
source, voice, family, split, SNR and timing classification.

Each method is scored on complete pairs only, with every missing/failing row and
incomplete pair counted in coverage. A separate common cohort includes both
conditions for all three methods, preventing a six-pair fusion subset from being
compared directly with a 125-pair ASR headline. Pair records capture newly missed,
recovered, inserted and removed terms and confidence changes. Group bootstrap
resamples whole utterance pairs and recomputes micro ratios, using 2,000 draws and
seed 20261012; a family bootstrap is also reported as a sensitivity analysis.
Zero-denominator metrics and invalid resamples stay undefined.

Historical cached recognition p50/p95 are separate from freshly measured local
posthoc stages. Neither is presented as current end-to-end latency. Engine word
probabilities and fusion support are not calibrated confidence.

`noise_scan.py` removes TEST before every trial. Its 32-point acoustic grid uses
the fusion calibration worker's predeclared bounds while preserving conservative
alias policy. Selection requires positive acoustic DEV evidence and low-confidence
opportunities, with no increased DEV false terms or word errors. It writes a
diagnostic candidate only; it never changes the deployment freeze. The current
cache cannot calibrate acoustic thresholds. Prior-reviewed TEST rows are explicitly
diagnostic replay, not a new blind holdout.

`noise_diagnostics.py` compares clean and noisy **recognized** phone streams using
unit edit disagreement and weighted phone distance. It uses no reference G2P and
does not claim phoneme accuracy or treat the clean recognizer as ground truth.

## Remaining fresh work

GPU authorization remains absent at `D:/runs/noise-ablation/gpu-authorized.json`.
No GPU/model-recognition entrypoint is invoked by these helpers. A future fresh
run must first observe the lead's authorization after the baseline/performance
slots, then hold `contextvoice.util.gpu_lock` with a bounded acquisition timeout,
release it after each batch of at most five minutes, and use the frozen settings.
Do not run duplicate heavy CPU ASR. Reuse newly produced caches first. Full
matched positive phone coverage, fresh GPU latency and acoustic sensitivity on
informative DEV recordings remain pending; LLM budget stays $0.
