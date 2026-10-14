# Workstream C-miner — personal dictation lexicon (Sprint 3)

Branch `w/s3-c-miner`. Regenerates offline from read-only copies under
`D:\contextvoice-data\user-dictation\` (Handy `history.db`, Spokenly `History/*.json`,
Wispr `flow.sqlite` when `History` rows exist).

## Run

```powershell
$env:PYTHONPATH="<worktree>\src"
& D:\contextvoice-data\venv\Scripts\python.exe scripts/mine_user_vocab.py
```

Outputs (private, on D: only):

| File | Role |
|---|---|
| `D:\contextvoice-data\sprint3-c\miner\user_vocab.context.json` | `ContextBundle` JSON for workstream T (`terms[]` with `text`, `spoken_forms`, `weight`, `kind`, `source`) |
| `D:\contextvoice-data\sprint3-c\miner\user_vocab.meta.json` | Per-term counts, date range, source breakdown |
| `D:\contextvoice-data\sprint3-c\miner\misrecognitions.json` | Heard→intended pairs + utterance ids (private) |
| `D:\contextvoice-data\sprint3-c\miner\stats.json` | Aggregate metrics only |

## Method

1. **Corpus** — One utterance per Handy row (prefer `post_processed_text`, else raw), Spokenly
   `transcription_text`, Wispr `History` best available text field.
2. **Vocabulary** — Regex extract camelCase/PascalCase, `file.ext`, acronyms, alnum identifiers,
   backtick spans, and Title Case multi-word names; frequency and first/last date per source.
3. **Misrecognitions** — Token-level `SequenceMatcher` replace ops between Handy raw vs
   post-processed when the post side looks technical; plus inconsistent surface forms of the same
   lowercased token (e.g. product-name spellings).
4. **Language** — Per utterance: count Dutch vs English function-word hits; thresholds documented
   in `stats.json` → `language.heuristic`.
5. **Style** — Word counts (p50/p95), filler-token rate, share of identifier-like tokens.

## Aggregate findings (2026-10-14 run)

| Metric | Value |
|---|---|
| Dictations | 704 (676 Handy, 28 Spokenly, 0 Wispr History in copy) |
| Distinct mined terms | 279 |
| Misrecognition candidate pairs | 342 |
| Language | en 533, mixed 100, nl 69, empty 2 |
| Words total | 39 325 |
| Utterance length (words) p50 / p95 | 29 / 195 |
| Filler rate | 2.8% |
| Identifier-like token rate | 7.2% |

Wispr copy had empty `History`; re-run after refresh adds that source automatically.

## For T / X

Load `user_vocab.context.json` like any project context file. Merge `spoken_forms` from
`misrecognitions.json` only on D: — do not commit. Weights scale with log term frequency.
