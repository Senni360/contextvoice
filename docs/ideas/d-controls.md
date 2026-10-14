# d-controls — false-insertion stress set (text only)

The sprint-3 core risk is a corrector "fixing" words that were already right.
This workstream is a hard, hand-written stress set for that failure plus a scorer,
so any resolver (Sol, Flash, local pipeline, rules) is graded on the same text.

## Artifacts
- `data/controls/dictation_controls.jsonl` — **632 items**, text only.
  Row: `{id, text, kind, traps:[{span, must_stay, tempting}], terms:[...]}`.
- `scripts/dictation_controls_data.py` + `scripts/build_dictation_controls.py` —
  hand-authored content and deterministic builder (seed 20261014); a test proves the
  shipped file rebuilds byte-identically.
- `scripts/score_controls.py` — scorer CLI. `tests/dictation_controls/` — 18 tests, all
  pass offline, no GPU, no network, no model calls, no secrets.

## Kinds (632 items, 302 trap spans, 311 correct terms)
| kind | n | shape |
|---|---|---|
| plain | 150 | no tech term at all; fillers/self-corrections ("uh, actually, wait, let's do the other one") |
| near-miss | 149 | ordinary words that must stay: react/swift/rust/cloud/node/cursor/go back/roest/map/klik... |
| correct-term | 150 | terms already right (useState, AuthProvider, Postgres, Docker, ESLint...) |
| mixed | 115 | correct terms *and* traps in one sentence |
| dutch-mixed | 68 | Dutch / Dutch-English dev speech that must not be translated |

8–60 spoken words each, lowercase, numbers spoken out, punctuation left unpolished.

## Scorer
```
python scripts/score_controls.py --controls data/controls/dictation_controls.jsonl \
  --predictions preds.jsonl --mode both --out runs/d-controls/report.json
```
`preds.jsonl` is `{"id","output_text"}` from any corrector; missing/duplicate/unknown ids
are rejected (`--allow-partial` overrides). Per kind and overall it reports trap spans
changed, correct terms changed, all other (non-trap) tokens changed, and tempting insertions.
`strict` = case sensitive; `lenient` = lowercased; punctuation is tokenisation in both, so
`strict` isolates the classic `react -> React` case flip.

## Self-check (identity vs trap-baited corrector)
- Identity: **0** trap and **0** non-trap changes in both modes (632/632 unchanged).
- Every trap rewritten to its `tempting`: strict **302/302** flagged, lenient only **48/302**
  because most near-miss traps are case-only flips (`rust`→`Rust`). Headline strict.

## Fit with S / X
- Gate benchmark for S: changing a trap span must be flagged/rejected; scorer gives FA per kind.
- Re-score saved sprint-2 Sol/Flash outputs offline by emitting `{id, output_text}` — no calls.
- Next: feed per-kind numbers into `docs/REPORT3.md`; add a two-dictation concatenation variant.
