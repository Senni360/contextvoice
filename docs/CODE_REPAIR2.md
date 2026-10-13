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
  --ready BALANCED_READY.json --output NEW_DEV_DIR `
  --evaluation-scope 'balanced seen-source DEV development' `
  --freeze-config D:/contextvoice-data/runs/s2-repair/frozen-code-v3.json
```

Freeze is written only after successful DEV replay. TEST requires `--split test
--config .../frozen-code-v3.json`, a new output directory and an explicit scope.
Full fixed FA inventory is checked. Both generators run before labels score
candidate coverage, unsafe alternatives and single-alternative counterfactual FA.
Offsets and serialized spans are in `candidates.jsonl`; counts and latency are in
`summary.json`. Presence/WER scoring can miss incorrect repeated-term occurrences.

Source/default pins live in the D: freeze; frozen v2 bytes/defaults are unchanged.
Earlier v003 development and original v000 TEST controls are seen/nonblind replay.
