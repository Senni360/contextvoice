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
Training ignores all heldout/test rows before loading their contexts or generating
features and labels.
`--evaluate-model PATH` is an evaluation-only mode that may score heldout rows;
it never refits weights, calibration or thresholds.
Use `--split dev` and `--split test` for separate human comparisons. Failed ASR
rows remain in evaluation denominators with zero hits and deletion WER; their FA
is explicitly unknown. Missing ASR IDs are listed, not silently scored as a full
dataset. An empty input cannot produce a successful evaluation report.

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

## Separate standin-context diagnostic

Using the same prescribed source/speaker partitions and fit settings, a model
trained on standin context completed in **2.39 s**. Artifact:
`D:/contextvoice-data/runs/s2-training/standin-prototype/{model,report}.json`.
This context is target-selected historical diagnostic context, not production.
Its threshold is 0.8203464: calibration accepted 22/22 safe spans, validation 20/20
with eight abstentions. On validation, raw/eager/conservative/trained target hits
are 14/40/36/34 out of 51; FA is 0/2/0/0 and word errors are 124/86/87/90 out of
313. The model reduces eager FA at a recall cost and **does not beat conservative
fusion**. Calibration worsens validation Brier 0.08705 to 0.10012. Even 0/20 unsafe
validation accepts has a Wilson 95% upper bound of 16.1%, not proven zero risk.

## New human TEST20 matched replay

Both models were fixed before evaluation on saved fresh Whisper hypotheses from
`D:/contextvoice-data/runs/s2-eval/mit-test20-v1/hypotheses.jsonl`, using canonical
`D:/contextvoice-data/datasets/s2-tech-human-100/manifest.jsonl`, `--split test`.
No human test audio, reference or target was used in fitting, calibration or
threshold selection. This is the first 20 clips of the 50-clip human TEST split;
the other 30 remain explicitly missing in the reports. All four policies are
identical with both artifacts: **20/20 targets, FA0, WER11/426 (2.582%)**. There is
no measured training gain. Current CPU replay is 77 ms (standin-trained) and 65 ms
(production-trained) for the 20 clips; this excludes ASR/audio load and model
training, and is not fresh end-to-end latency.
There are **zero proposed replacement spans** in this subset: identical output
does not validate the classifier's handling of real human mishearings. Reports
include opportunity/substitution/abstention counts and the immutable model SHA256.

Reports are under `runs/s2-training/human-test20-{production,standin}/report.json`.
The probability estimates remain synthetic-derived; human calibration is not
established by identical outputs on this easy subset.

## Full human100 immutable-model comparison

Completed saved Whisper output `runs/s2-eval/mit100-v1/hypotheses.jsonl` contains
all 50 DEV and 50 TEST rows from the canonical manifest. Both immutable models
were replayed separately on each split; no fitting/calibration/threshold changed.

**TEST50:** raw, conservative, eager and both trained models all give **50/51
target hits (98.04%), FA0, WER25/1028 (2.432%)**. All 50 ASR rows succeed. There
are zero replacement opportunities and zero substitutions; no training benefit
or human correction capability is established.

**DEV50:** both trained models and raw/conservative give **47/57 target hits,
observed FA0, WER390/1046 (37.285%)**. Sixteen failed ASR rows remain in these
denominators; their FA is unknown, not measured zero. There is one replacement
opportunity, which both models abstain on. Eager replacement gives 48/57 hits
with the same observed FA/WER. Human DEV was not used for fitting either model.

Reports: `D:/contextvoice-data/runs/s2-training/human100-{dev,test}-{production,standin}/report.json`.
They list complete manifest coverage, known ASR failures, counts of opportunities,
substitutions and abstentions, and exact evaluated model hashes. CPU replay wall
times were 0.11–1.16 seconds per 50-clip/single-model comparison; this is cached
postprocessing only, not fresh end-to-end latency. Existing artifacts remain:
production SHA256 `aea4dc750a5068d056d6190befdf3ccf54847614992344ca3426320656207e48`,
standin SHA256 `d0e202b29f760ffb4025de1ca6c591872d2d8dcee690818bb28216b88c4b9284`.

Optional hard-synthetic fitting is not required for this result. Its 48 DEV clips
provide three fictional families and eight voices, but all eight voices overlap
the declared TEST split. An independent speaker test would require reserving
voices before fitting and reporting the reduced cohort; do not call a full96
same-voice replay a source-and-speaker-disjoint result.

## Hard-real follow-up: consumption and first support checkpoint

`scripts/training_hard_real.py` consumes cached portable v1 raw Whisper rows.
It imports no speech model, uses no GPU/LLM and adds no dependencies. `inspect`
snapshots complete flushed JSONL rows and examines **DEV only**. A later append
cannot change a run. `--ready` consumes the screened immutable miner publication,
checks its manifest hash, and matches every policy's FA inventory to the same
full frozen context. Flagged references and failed ASR are excluded and counted;
these are eligible-success stress results, not population accuracy.

Initial checkpoint at 17:26 (before the 18:15 deadline): 92 eligible raw DEV
clips, three source groups/nine speakers, six proposal examples, all safe and
none unsafe. `hard-real-checkpoint-1726` therefore saved a **separate untrained,
disabled policy**, threshold `1.000001`, not a learned/calibrated model. TEST
remains unscored. Raw rows are a preliminary diagnostic; the final experiment
uses the miner's screened publication, whose references remain provisional
publisher transcripts rather than independently listened gold.

Published v000 DEV has 19 clips: five genuine lexical-miss clips, four formatting
clips and ten controls. Its five existing-fusion proposals are **all formatting**;
there are zero proposed lexical recoveries, one source family and four speakers.
This cannot support learning a lexical correction policy.

The optional `--proposals repair` imports
`contextvoice.fusion.suggestions.suggest` explicitly. The generator remains
heard-first/lossless and supplies ambiguous context alternatives. Its scores are
text/G2P similarity heuristics, not acoustic evidence or probabilities. Training
uses exactly those proposals with the existing 22-feature contract. The
conservative comparison still runs the unchanged conservative fusion; eager and
trained comparisons consume the selected generator. No product default or
shared pipeline changes are made by this experiment.

DEV partitions use lexicographically sorted connected components of sources and
speakers, assigned round robin to train/calibration/validation. Every linked
lecture or meeting speaker stays in one partition. No references, ASR scores or
targets determine assignment. This avoids discarding scarce clips merely because
independent source/speaker sorts disagree. At least three independent components
are required. Known audio hashes must also be disjoint.

Predeclared hard-real support gates require at least 20/10/10 candidate examples
in train/calibration/validation; train and calibration each need three safe and
three unsafe examples and three safe recoveries of **originally lexically missing
targets**. Insufficient support saves an explicitly untrained disabled policy;
Brier/calibration estimates are unavailable. Supported fitting uses the existing
CPU logistic/Platt implementation and its minimum five error-free calibration
accepts. Validation remains untouched by parameter/threshold selection.

```powershell
$env:PYTHONPATH = "$PWD\src"
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $python scripts/training_hard_real.py inspect `
  --ready D:/contextvoice-data/runs/s2-hard-human/READY.json `
  --training-controls D:/contextvoice-data/runs/s2-hard-human/expanded-v2/pool-heard.jsonl `
  --generator-freeze D:/contextvoice-data/runs/s2-repair/frozen-v2.json `
  --proposals repair --output D:/contextvoice-data/runs/s2-training/hard-real-inspect-NEW
& $python scripts/training_hard_real.py fit `
  --ready D:/contextvoice-data/runs/s2-hard-human/READY.json `
  --training-controls D:/contextvoice-data/runs/s2-hard-human/expanded-v2/pool-heard.jsonl `
  --generator-freeze D:/contextvoice-data/runs/s2-repair/frozen-v2.json `
  --prior-test-manifest D:/contextvoice-data/datasets/s2-hard-human-v000/manifest.jsonl `
  --proposals repair --output D:/contextvoice-data/runs/s2-training/hard-real-final-NEW
# Run only after final DEV fit/support decision; do not refit after this score.
& $python scripts/training_hard_real.py score `
  --run D:/contextvoice-data/runs/s2-training/hard-real-final-NEW `
  --output D:/contextvoice-data/runs/s2-training/hard-real-test-NEW
```

`OPPORTUNITIES.json` is written before fitting. `FREEZE.json` retains the artifact
SHA256, input snapshots/hashes, publication metadata, ordered group assignments,
proposal mode and code hashes **before TEST scoring**. Scoring refuses changed
artifact/code/snapshot bytes or shared DEV/TEST sources, speakers, clips or audio.
Reports include raw/conservative/eager/trained TermAcc, full-context FA, WER,
proposal/substitution/abstention counts, source/speaker counts and probability
support/Brier when a fit exists. Separate lexical-clip and originally missing
lexical-target metrics prevent case-only wins being presented as lexical recovery.
No lexical TEST clips means lexical TEST evidence is unavailable, not zero errors.

The repair worker fixed generic inflection/stem rewrites after inspecting v000
TEST controls. That v000 replay is therefore a **NONBLIND safety regression**.
Generator v2 is fixed to commit `17aec17535949302b966018fa4113695e119e6bd` and
SHA256 `2de13e43c66d6a419c367cfe072ecef9ebeb394866ace93917c1abdfd90b5ffd`
of the committed Git blob with CRLF normalized to LF. Consumption checks both the
committed blob and the imported source, and uses the exact saved defaults
(.35 lexical similarity, .24 proxy distance, .68 candidate score). Earlier
controls and later unseen lexical rows are reported separately. No classifier
parameters or acceptance thresholds use either TEST cohort.

`--training-controls` retains additional **DEV negative controls only** from
the frozen raw cache. Screened published rows load first; duplicate source/clip
identities retain the publication's annotations. Additional raw positives,
formatting/inflection cases, flagged references and every supplemental TEST row
are discarded before context/feature access. This avoids making the publication's
ten DEV control quota an artificial cap on unsafe training/calibration examples.
Raw controls still have provisional publisher references and are identified in
reports; they are not independently listened gold. Both the complete DEV training
pool and the screened publication DEV subset receive matched metrics. The final
TEST cohort comes solely from the screened immutable publication.

Both old artifact bytes remain fixed: production SHA256
`aea4dc750a5068d056d6190befdf3ccf54847614992344ca3426320656207e48`,
standin SHA256 `d0e202b29f760ffb4025de1ca6c591872d2d8dcee690818bb28216b88c4b9284`.

## Actual hard-real fit checkpoint (17:53)

`runs/s2-training/hard-real-v003-actual-fit-checkpoint` is an actual new CPU
logistic fit, distinct from the earlier unfitted support checkpoints. It uses
screened v003 positives/formatting cases/controls plus 1,005 additional raw DEV
negative controls. Total DEV: 1,137 clips, 115 source groups and 85 speakers.
Train/calibration/validation contain 300/361/476 clips, 36/39/40 source groups,
30/29/26 speakers and 67/50/82 candidate examples. Safe examples: 18/11/9;
safe genuine lexical recoveries: 10/6/5. Partitions share no source/speaker/audio.
CPU wall time: 57.43 seconds; GPU/LLM spend $0 and no new dependencies.

The fit **fails to generalize into an automatic correction policy**. Calibration
requires a negative slope, so the existing monotone calibrator falls back to a
constant safe-replacement probability of 0.230769. Threshold stays `1.000001`:
zero substitutions, all 189 DEV proposal spans abstained. Validation raw-model
Brier is 0.08508; calibrated Brier worsens to 0.11235 (82 examples, nine safe).
Calibration Brier is 0.28144 raw / 0.17172 calibrated (50 examples, 11 safe).
The calibration set does not identify a useful transferable ranking. Lower
training loss is not evidence of a correction win.

Screened DEV132 matched replay, using identical full frozen FA inventories:

| Policy | Hits / targets | FA | Word errors / words | Substitutions / abstentions |
|---|---:|---:|---:|---:|
| Raw | 15/151 | 7 | 360/2852 | 0/0 |
| Conservative | 15/151 | 8 | 360/2852 | 1/0 |
| Eager repair | 36/151 | 17 | 346/2852 | 36/0 |
| Trained, disabled by calibration | 15/151 | 7 | 360/2852 | 0/36 |

On 99 genuine lexical-miss DEV clips, eager recovers 19/113 missing targets,
FA16, WER309/2078, with 33 substituted spans. Raw/disabled recover 0/113,
FA6, WER323/2078. These are conditional stress metrics and **DEV** results;
eager gains cost false insertions, and no learned improvement is established.
TEST is still unscored at this checkpoint. Artifact SHA256:
`f31a42faf118da5c6ead7640c682a21b5b003987f129f19fa0270ef19123ef7e`.
