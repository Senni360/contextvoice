# Prompt lab offline (`promptlab-offline`)

**Question.** Which generative correction system prompts should sprint 4 A/B first, given
where tokens go and which error modes hurt accuracy?

**Method.** Read `docs/analytics/tokens.md` on `w/s3-an-tokens` (prompt map, trims, latency
caveat). `docs/analytics/errtax.md` is not on `w/s3-an-errtax` yet; buckets E2–E8 follow
`docs/results/ERROR_ANALYSIS.md` miss categories plus SPRINT3 gate rules (case/entity trap,
strict controls). Drafted five candidate SYSTEM strings plus B0 baseline; context budgets
from tokens trim table. No API calls. Artifacts (2026-10-14):
`D:\contextvoice-data\analytics\promptlab-offline\candidates.json`,
`eval_plan_s4.md`, `prompts/B0_baseline.system.txt`, `prompts/P1–P5_*.system.txt`.
S4 run order: P2 → P3 → P5 → P1 → P4.

## Error buckets (errtax stand-in)

| ID | Mode | Sprint evidence |
|---|---|---|
| E2 orthographic | Sound-alike identifier miss | 416/619 plain DEV misses orthographic |
| E4 lexical/missing | Term never in hypotheses | 72/86 Gemini-only wins lack candidate |
| E5 genuine wrong | Unsafe LLM substitution | 12 Sol events → 2 after gate (private61) |
| E3/E7 case & entity trap | Context forces framework name | resolver note; gate case rule |
| E6 context checklist | Over-trust ranked terms | tokens: 1819 tok context dwarfs transcript |
| E8 negative control | FA on no-term dictation | 25 controls in private61 |

## Candidate map

| ID | Intent | Token lever (est.) | Primary buckets |
|---|---|---:|---|
| P1 compact-context | Trim prior/terms; de-checklist context | ~672 | E6, E2 |
| P2 phonetic-anchor | Sound-before-context edits | ~1483 | E5, E2 |
| P3 entity-disambig | Ordinary word vs project entity | ~900 | E3, E7 |
| P4 spans-minimal | Flash spans + tiny prior | ~539 | E5, E4 (local only) |
| P5 conservative-abstain | Under-edit bias for gate | ~700 | E5, E8 |

Baseline B0 matches `resolve/generative.py` SYSTEM (~1483 tok with default context).
tokens.md: −54% on P1 budgets but ≤~236 ms prefill — **not** enough alone for ≤1.5 s p50;
still test P1/P4 for FA and cacheability.

## Numbers (offline estimates only)

- Prompt sizes from tokens.md trim table; SYSTEM strings not re-tokenized this run.
- Expected private61 gate-surrogate: P5 and P3 cut inherited wrong; P2 risks E4 unless
  ASR keyterms improve (T/U), not prompt alone.

## Product meaning

- **P2 + P3** encode rules the proposal gate enforces in code; winners → shared resolver note
  (tokens item 1: dedupe instructions).
- **P4** fits latency tier; pair with prefix caching (tokens item 4).
- **P1/P5** trade recall for safety — acceptable only if review gold shows ≤1 genuine wrong.

## Next steps (sprint 4)

1. Execute `eval_plan_s4.md` on dev split with frozen gate.
2. Re-tag candidates when `errtax.md` lands on `w/s3-an-errtax`.
3. One implementation PR wiring `candidates.json`; no prod prompt churn.
