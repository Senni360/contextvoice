# Sprint 2 miss fix

Optional product adapter: `contextvoice.fusion.spoken_forms:suggest`. It adds whole
dotted-token alternatives with an identical suffix and at most one changed lexical
component. Component spelling similarity must be >=0.85; existing G2P thresholds
still apply. Every proposed spelling comes from supplied context. Heard stays FIRST,
plain output stays exact, and existing code-v3 proposals remain intact. No automatic
selection, target aliases, new dependencies, shared-file edits, paid calls or GPU work.

## Current baseline causal counts

Counts pair `(clip id, exact distinct target spelling)` and rescore saved outputs
against the complete fixed FA inventory. Cloud and local audio/reference pairing,
saved metrics, code-v3 source hash, proposal slots and selected outputs are checked.

- Balanced TEST55, 58 targets: Gemini **40**, code-v3+Luna **19**. Both **16**,
  Gemini-only **24**, local-only **3**, neither **15**. The set difference is 24,
  while the net difference is 21. Gemini-only: absent exact context-term inventory
  **3**, no offered candidate **15**, offered but kept/rejected **5**, rendering **1**.
  Of the 3 inventory absences, `Ur` is present in prior summary/snippet text but
  uncollected; `SHA` and `gradient ascent` have no exact spelling there. Thus strict
  source-context absence is **2**, and candidate/extraction absence together is **16**.
- Fresh TEST219, 237 targets: Gemini **172**, local **114**. Both **86**, Gemini-only
  **86**, local-only **28**, neither **37**. Gemini-only: inventory absent **8**,
  not offered **72**, kept/rejected **0**, rendering **4**, resolver failed **2**.
  All 8 inventory absences also lack exact spelling in prior summary/snippets.
  One cloud and two local failed clips remain in the denominator with zero target
  hits and deletion WER; FA totals cover successful outputs only.
- Balanced lexical FA: local **1**, cloud **3**; WER **167/1121**, **174/1121**.
  Fresh lexical FA: local **12**, cloud **6**; WER **444/4904**, **658/4904**.
- Saved Luna used **original production context**, not actual ranked-64 context.
  Original/actual ranked target coverage: balanced **55/58 → 54/58**;
  fresh **216/237 → 216/237**. Ranked-context candidate coverage was replayed separately.

Each of the 24 balanced and 86 fresh Gemini-only target diagnoses, with heard/local/
Gemini text, context flags, offered candidates and exact saved decision slot/choice
indices, is in `D:/contextvoice-data/runs/s2-miss-fix/{balanced,fresh}-baseline/gemini-only.jsonl`.
Full paired target records and aggregate counts are beside it in `targets.jsonl`
and `summary.json`. No target-level failure is silently dropped.

## Frozen rule result

Only balanced DEV selected the rule. `QuarksMode.org` can now offer the existing
`quirksmode.org` context spelling. DEV55 missing-target offers **13/66 → 14/66**,
one new alternative, zero new reference-absent/FA/WER-risk alternatives under the
existing metrics. DEV10 controls unchanged. Original and actual ranked-64 agree.
Freeze: `D:/contextvoice-data/runs/s2-miss-fix/spoken-forms-freeze-v1.json`, made
before TEST replay; module SHA256 LF `74e390c75fddf242d9b0a47bdce9aee784668143b9a3dedb22d83575650aa6d6`.

Frozen balanced seen REPLAY: **26/58 → 26/58** offered under original context,
**25/58 → 25/58** under actual ranked-64. Fresh already-observed regression:
**117/237 → 117/237** under both. No new TEST candidates; balanced10/fresh20 controls
and fresh30 formatting clips unchanged. This is a narrow DEV coverage fix with
**no measured TEST coverage or automatic accuracy gain**. No retuning after TEST.

Artifacts: `dev-{original,ranked64}`, `{balanced,fresh}-test-{original,ranked64}`
under `D:/contextvoice-data/runs/s2-miss-fix`. Each has `candidates.jsonl` and
`summary.json`. Candidate coverage is an opportunity for user/decider selection,
not a recovery claim. Frozen baseline unsafe alternatives were not removed.

## Run / integrate

From this worktree in PowerShell:

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/s2-miss-fix/src'
$env:CONTEXTVOICE_ENV = 'C:/Users/senni/contextvoice/.env'
$py = 'D:/contextvoice-data/venv/Scripts/python.exe'
& $py scripts/miss_analysis_s2.py --help
& $py scripts/miss_analysis_s2.py --mode replay --ready D:/contextvoice-data/runs/s2-hard-human/READY_BALANCED_TECHNICAL.json --split test --output D:/contextvoice-data/runs/s2-miss-fix/manual-balanced-replay --scope balanced-seen-REPLAY --frozen D:/contextvoice-data/runs/s2-miss-fix/spoken-forms-freeze-v1.json
& $py -m pytest tests/miss_fix -q --basetemp D:/contextvoice-data/tmp/s2-miss-fix-manual-unique
```

Existing eval proposal-adapter loading accepts this module directly. Root can opt
in with `--proposal-adapter contextvoice.fusion.spoken_forms:suggest` and the above
source hash; app/CLI wiring remains root-owned. Keep it optional. Validation:
**21 focused CPU/offline tests pass**, including repeated target names across clips,
failed-output denominators, guarded fragments and frozen baseline preservation.
