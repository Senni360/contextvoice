# Per-span decision interface

`contextvoice.decision` is independent of pipeline/fusion. It chooses keep, ask,
or substitute from offered candidates. Heard text is always option 0, regardless
of the caller's candidate order. Backend errors and malformed LLM JSON preserve
heard text. The module does not load ASR, phonetics or GPU models.

```python
from contextvoice.decision import apply_decisions, decide, heard_first, trained

result = decide(span, candidates, ctx)  # default: keep exact heard; p=None
choice, p = result                     # compact API; safe output and probability
result.action                         # "keep", "ask", or "substitute"
result.suggested                      # candidate hint; ask never changes choice

details = []
safe_rich = apply_decisions(rich, ctx, decider=heard_first(), decisions=details)
# heard_first() shows uncertain hints without automatic replacement.
# heard_first(show_hints=False) preserves heard without ask actions.

engine = trained("D:/contextvoice-data/runs/s2-training/prototype/model.json")
safe_rich = apply_decisions(rich, ctx, decider=engine, decisions=[])
```

Load a trained engine once. `TrainingBackend.load` lazily imports the training
worker's `DecisionModel.load` and `extract_features`; no duplicate feature
implementation or dependency is added. It calls `model.decide(...,
transcript=rich.base.text)` and checks `model.predict(extract_features(...))`.
Only terms actually present in `ctx.terms` are eligible. A saved model abstention
is a veto: configurable decision thresholds can tighten its policy, never undo
its saved disabled threshold (`1.000001`). Construction errors such as missing
artifact/module are explicit; runtime inference errors fall back to heard.

`apply_decisions` returns a new transcript of the same subtype, preserving base,
phones, timing, punctuation/gap spans and original alternatives. Keep/ask put
heard first; substitute puts the chosen candidate first. It never changes the
input objects or rewrites text outside spans. `FusedTranscript.plain()` keeps
its concatenation contract; shared `RichTranscript` keeps its joining contract.
Pass a fresh `decisions` list for UI/eval action and probability metadata.
Candidate scores remain their original raw evidence, including in `.annotated()`;
use `Decision.p` for a probability label in UI. The shared span format has no
calibration/action fields. Integration must respect these decisions rather than
send ask alternatives to another stage that silently selects them.
An existing heard candidate retains its original score. When it is absent, a
new heard anchor has score 0 as a missing-evidence placeholder, never confidence.
This placeholder can be filtered by legacy `.annotated()` score thresholds;
the `decisions` list is the reliable source of ask hints for the app.

## Probabilities and thresholds

`p` estimates whether the **suggested replacement is correct/safe**. It is not a
softmax over candidates; `1-p` is not heard-correct confidence. On ask, `choice`
is heard but `p` still describes `suggested`. Uncalibrated scores and LLM
self-ratings have `p=None` and cannot automatically substitute.

Supported calibration sources:

- Training artifact: Platt fit supplied by `contextvoice.training`, identified
  by model JSON SHA256. Sample support/disabled policy belongs to that model.
- `EmpiricalCalibration.load(path)`: observed correct/count per score bin,
  explicit backend identity, dataset, DEV/calibration split and independent groups.
  This is a sample frequency estimate, not a guarantee of calibration on new speech.
  A different backend/model cannot reuse it. Out-of-range scores stay uncalibrated.

`Thresholds` defaults: substitute p≥0.98, ask p≥0.20, minimum runner-up margin
0.05, empirical bin support≥20. Smaller bins may display an estimated p but cannot
automatically replace. `auto_substitute=False` disables automatic replacement.
`show_uncalibrated=False` suppresses uncalibrated ask hints. LLM responses do not
measure a runner-up margin; enabling replacement after fitting an LLM-specific
calibrator also requires explicitly setting `min_margin=0`.

```python
from contextvoice.decision import (
    Decider, EmpiricalCalibration, ScoreBackend, Thresholds, llm,
)

engine = Decider(
    ScoreBackend(),
    calibration=EmpiricalCalibration.load("D:/contextvoice-data/runs/s2-decision/calibration.json"),
    thresholds=Thresholds(auto_substitute=False),
)
# Optional: explicit cloud model ID, through shared llm.chat only.
# No LLM is called until a span is decided. Confidence stays uncalibrated.
engine = llm("YOUR_EXPLICIT_MODEL_ID")
```

LLM output is strict JSON `{action,index,confidence}`. Index must address the
offered options; arbitrary text, duplicate keys, booleans as indices, nonfinite
ratings, extra keys, contradictory actions and fenced output are rejected.
Prompts carry context/transcript as untrusted JSON data. Invalid output, transport,
timeout or budget errors preserve heard without logging exception text. Calls use
`contextvoice.llm.chat`, tag `s2-decision`, JSON mode, max128 output tokens,
20-second timeout and a cumulative tag budget at most $0.75. No raw response is
stored. `JevBackend` returns `jev_key_missing` when absent, otherwise
`jev_not_implemented`; the stub never makes a request.
The LLM adapter accepts cloud model IDs; local Ollama requests are rejected to
keep this worker's interface out of the shared GPU residency lane.

## Measured DEV controls (2026-10-13)

Run from this worktree with the shared Python and main .env:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/decision_controls.py
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/decision -q `
  --basetemp D:\contextvoice-data\tmp\s2-decision-YOUR-UNIQUE-RUN
```

CPU replay uses saved actual Whisper tiny.en hypotheses, synthetic Kokoro controls,
clean DEV only. Lexical candidate generation comes from existing `lexical_rich`
with canonical context candidates; no reference enters candidate generation.
The fixed 16-term project+garden inventory is used in all scores. No new decoding,
LLM calls, GPU work or TEST-family fitting is performed. Spend $0; no new dependencies.

31 DEV utterances fit score bins; 25 disjoint-family DEV utterances tune thresholds.
Each subset contains positive and negative families. The exact-match bin estimates
p=5/22=0.2273; a lower-score bin has 0/9 correct. These tiny, synthetic frequencies
are not human calibration. On the **25-row tuning subset**, thresholds 0.05–0.20
recover 5/5 targets but insert 19 false terms in 20 negatives. Conservative policies
retain 3/5 targets and zero false terms. The saved policy disables automatic
substitution; user confirmation is required for recall beyond heard text.

Full 56-row DEV replay (descriptive; includes the fit/tune rows):

- Unhinted heard: TermAcc 3/10, TermFA 0, WER 25/387 = 6.460%.
- Saved project-hinted ASR comparison: TermAcc 6/10, TermFA 21,
  negative insertions 21/46, WER 39/387 = 10.078%.
- Selected decision over unhinted heard: TermAcc 3/10, TermFA 0,
  WER 25/387; 44 ask spans, zero substitutions.

This preserves unhinted accuracy and exposes review hints. It does **not** prove
the decision stage removes 21 inherited hinted-ASR errors: it operates on the
separate unhinted anchor. Abstention cannot remove false terms already in heard.
Human accuracy, confirm-accept accuracy, warm latency and held-out performance
are unmeasured. Evidence: `D:/contextvoice-data/runs/s2-decision/controls-dev.json`,
`calibration.json`, `thresholds.json`. No default semantic substitution is justified
by these controls; revisit with the training worker's fresh data and held-out groups.

The real training prototype was loaded after merging main into this worker branch.
A `use state` smoke decision gave p=0.586093 and `ask`, preserving `use state`
through `apply_decisions`. This checks integration and its disabled-threshold
veto; it is an authored smoke input, not acoustic or calibration performance.
