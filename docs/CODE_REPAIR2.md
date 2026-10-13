# Code identifier suggestion experiment

Opt in with `contextvoice.fusion.code_suggestions.suggest(transcript, ctx)`.
It retains heard text first, `.plain()` exactly, and `phones=None`. Alternatives
are exact context terms. Scores are text-derived G2P similarity heuristics, not
probabilities; offering the correct name does not establish a recovery win.

Slash, dot, camel and snake compounds derive spaced and folded pronunciation
forms from spelling alone. One or two adjacent lexical heard words can match a
whole compound. Ordinary phrases retain frozen v2 rules. Negation/function words,
punctuation/path fragments, known correct identifiers and inflection changes stay
protected. No term-specific aliases, models, downloads or new dependencies.

Defaults retain v2 thresholds: lexical similarity .35, proxy distance .24,
candidate score .68. Additional bounds: four code parts, two heard words,
4096 proxy comparisons. Heard output never changes automatically.

Use the shared CPU environment with this worktree on `PYTHONPATH`:

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/s2-repair/src'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/repair_code_s2.py `
  --ready D:/contextvoice-data/runs/s2-hard-human/READY_BALANCED_TECHNICAL.json `
  --output NEW_OUTPUT_DIR --split dev `
  --evaluation-scope 'balanced seen-source DEV development' `
  --config D:/contextvoice-data/runs/s2-repair/frozen-code-v3.json
```

Freeze is written only after successful DEV replay. TEST requires `--split test
--config .../frozen-code-v3.json`, a new output directory and an explicit scope.
Full fixed FA inventory is checked. Both generators run before labels score
candidate coverage, unsafe alternatives and single-alternative counterfactual FA.
Offsets and serialized spans are in `candidates.jsonl`; counts and latency are in
`summary.json`. Presence/WER scoring can miss incorrect repeated-term occurrences.

Source/default pins live in the D: freeze; frozen v2 bytes/defaults are unchanged.
Earlier v003 development and original v000 TEST controls are seen/nonblind replay.

Measured balanced technical replay (55 lexical clips plus 10 controls per split):

- DEV: v2 and v3 offer 13/66 missing lexical targets across 13 clips; 5 metric-unsafe
  alternatives, 3 reference-absent alternatives, zero control alternatives.
- TEST replay: v2 offers 14/58 targets across 13 clips; v3 offers 26/58 across 25
  clips. Alternatives rise 19 to 31; metric-unsafe/reference-absent counts stay 1.
  All 10 controls have zero alternatives. The 12 added offers are concentrated in
  one previously seen lecture, for `Ur/Web`; this is not blind generalization.
- All 130 transcripts retain exact heard text. Warm CPU p50/p95: DEV v2 4.9/25.1
  ms, v3 8.8/28.5 ms; TEST v2 4.5/28.5 ms, v3 7.1/33.7 ms. V2 runs first in the
  shared G2P process; warm timings provide the useful comparison.
- Original v000 regression: all 32 exact; v3 matches v2's candidate counts and
  risks, including two unsafe alternatives on DEV controls and none on TEST controls.

Artifacts: `D:/contextvoice-data/runs/s2-repair/code-v3-balanced-dev` and
`code-v3-balanced-test-replay`; `code-v3-v000-{dev,test}-nonblind` holds regressions.
V3 froze after DEV at 16:11:56 UTC, before TEST; thresholds were unchanged and no
TEST tuning followed. Split seed 20261013 assigns whole lectures/meetings; four
speakers overlap. Of 110 lexical clips, 94 audio events were previously scored
(72 same IDs, 22 relabelled) and 16 are new audio from seen sources. Fresh lectures
and T3 synthetic voices are separate. Validation: 238 fusion tests and Ruff pass;
$0, CPU only. Actual recovery still requires a separately evaluated D/LLM decision.
