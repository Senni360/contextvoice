# Sprint 2 CPU decision classifier

The prototype learns whether a proposed context term is a safe replacement for
an ASR span. It uses saved independent DEV ASR, a regularized logistic fit and
Platt calibration. It loads no speech model, uses no GPU/LLM and adds no dependencies.
It is experimental and is not a production default.

## Runtime contract

```python
from contextvoice.training import DecisionModel, extract_features

model = DecisionModel.load("D:/contextvoice-data/runs/s2-training/prototype/model.json")
result = model.decide(span, span.candidates, context_bundle, transcript=asr_text)
# result: action, text, probability, candidate, reason
```

`substitute` selects a supported term in `ctx.terms`. `abstain` and `keep` preserve
the exact heard text. A replacement must reach the artifact threshold and lead
the next distinct candidate by at least 0.05 probability. No supported replacement
returns `keep` with `probability=None`. Duplicate candidate texts are collapsed.

Probability estimates **safe replacement**, independently for each candidate.
It is not a softmax, and `1-p` is not confidence that the heard text is correct.
Callers must supply the same ASR transcript used for feature extraction during
training. Missing, extra, nonfinite features or incompatible models raise an
exception; callers should preserve heard text on failure.

`D:/contextvoice-data/runs/s2-training/interface.json` records the exact ordered
22-feature contract, artifact fields and arithmetic. Use `extract_features`, not
a separate implementation. Features include candidate/ASR scores, spelling and
spoken-form similarity, format structure, context relevance/mentions/competition,
term kind and ASR coding cues. References, targets, IDs, speakers and splits never
enter the predictor. JSON contains means/scales/weights/intercept, monotone Platt
slope/intercept, thresholds and training metadata. Inference uses standard Python
plus existing ContextVoice types; NumPy is imported only by fitting.

## Reproduction

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-training
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $python scripts/training_s2.py `
  --predictions D:\contextvoice-data\runs\baselines-real\paired-dev420-whisper-quality\synth-coding-production--plain.jsonl `
  --dataset D:\contextvoice-data\runs\baselines-real\paired-dev420-frozen\synth-coding-production `
  --output D:\contextvoice-data\runs\s2-training\prototype
& $python -m pytest tests/training -q `
  --basetemp D:\contextvoice-data\tmp\s2-training-r1
```

The loader accepts baseline JSONL (`base_transcript`/`hypothesis`) or Sprint 2
`hypotheses.jsonl` (`transcript`/`heard_text`), plus a manifest directory/path.
Select a backend with `--backend` when the file contains multiple ASR engines.
Training ignores all heldout/test rows before reading their contexts or references.
`--evaluate-model PATH` is an evaluation-only mode that may score heldout rows;
it never refits weights, calibration or thresholds.

## Independence and decision policy

Source groups mean repository, original talk/session or document, not a common
TTS engine. Sources and speakers receive deterministic three-way assignments;
crossed cells are discarded so **both source and speaker are disjoint**. Training,
calibration and validation additionally reject shared utterance IDs and known
audio hashes. At least three sources and speakers are required for fitting.
Already heldout human speech remains evaluation-only.

Labels are generated after reference-free feature extraction from existing
fusion proposals: the replacement must appear in the reference, not increase word
errors, not reduce target hits, and add no false inventory terms. This is a
conservative proxy for span correctness, not a manual annotation. References and
targets are used only for labels and scoring.

Weights use training only. Calibration and automatic-substitution threshold use
calibration only. Untouched validation is scored after these are fixed. Threshold
maximizes calibration accepts with zero observed unsafe accepts and at least five
accepts. Insufficient support saves threshold `1.000001` to disable substitution.
Zero observed errors does not guarantee zero real risk; reports include a Wilson
upper bound when there are accepted spans.

## First measured increment

Frozen production-context synthetic DEV: 420 input clips; joint source/speaker
partition retained 92 training, 30 calibration and 30 validation clips, discarding
268 crossed cells. Only clips with proposals produce classifier examples:
59 training examples (16 safe), 29 calibration (8 safe), 23 validation (4 safe).
CPU wall time was **21.18 s**, including feature creation and matched text replay.

Calibration supports only four error-free accepts above 0.5 probability, below
the minimum five; automatic substitution is disabled. Validation Brier improved
from 0.26870 raw to 0.20265 calibrated, but this is a small synthetic sample and
does not establish human calibration.

| Validation, 30 clips | Target hits / count | Total TermFA | Word errors / words |
|---|---:|---:|---:|
| Raw ASR | 14/51 | 8 | 124/313 |
| Conservative fusion | 17/51 | 12 | 113/313 |
| Eager candidate replacement | 17/51 | 23 | 114/313 |
| Trained policy, disabled by support gate | 14/51 | 8 | 124/313 |

This is a **negative correction result**: the trained artifact retains raw ASR,
reducing false insertions relative to eager/conservative replacement but losing
their target/formatting gains. It cannot fix missing candidate coverage and should
not be enabled as a default on this evidence. Model and compact measured report:
`D:/contextvoice-data/runs/s2-training/prototype/{model,report}.json`.

New-human matched evaluation is pending saved ASR hypotheses. No human test audio,
references or targets have been used to train or select this artifact.
