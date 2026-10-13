# Sprint 2 decision training

No learned correction gain was established. CPU-only, no new dependencies;
automatic substitutions remain disabled.

DecisionModel.load(path), extract_features(span,candidate,ctx,transcript='') and
model.decide(...) expose calibrated binary SAFE REPLACEMENT probability.
Abstention preserves heard text; similarity and LLM self-ratings are not confidence.

| Experiment | Outcome |
|---|---|
| Initial production | Four safe calibration accepts; disabled |
| Standin context | No gain over conservative; Brier worsened |
| Original hard-real CPU fit | Calibration constant; disabled |
| Balanced supported protocol | Unfitted: validation only2 examples |
| Balanced weights-only diagnostic | Actually fitted, frozen, forced disabled |

New DEV sources only supply supplemental raw negative controls.
Train/calibration/validation21/53/2 examples, safe6/4/1, source groups2/3/1.
Four safe calibration examples cannot support the required five safe accepts.

Fresh219 raw/conservative/disabled fitted model:0/237 lexical hits, FA3,
WER553/4904=11.28%. Zero substitutions/164 abstentions.
Fresh Brier0.23941→0.48751 worsens. Eager proposals116/237 with FA18 are unsafe.

One-line provenance: screened publisher transcripts and strictly prior context;
balanced TEST is replay, fresh TEST source/speaker holdout. Old models remain fixed.

Pointers D:/contextvoice-data/runs/s2-training/:
READY_BALANCED_PROTOCOL_DISABLED.json (unfitted),
READY_BALANCED_WEIGHTS_DIAGNOSTIC.json (actually fitted, disabled),
HEADLINE_1900.json.

Reproduce without fitting:

```powershell
$env:PYTHONPATH="$PWD\src"
& D:\contextvoice-data\venv\Scripts\python.exe scripts/training_frozen_replay.py --run D:/contextvoice-data/runs/s2-training/balanced-code-v3-weights-diagnostic-v1 --ready D:/contextvoice-data/runs/s2-hard-human/READY_FRESH_TECHNICAL.json --output D:/contextvoice-data/runs/s2-training/new-replay
```

Next work: independent safe/unsafe calibration and candidate coverage.
