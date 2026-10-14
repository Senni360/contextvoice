# Prompt lab offline (`promptlab-offline`)

**Question.** Which generative correction system prompts should sprint 4 A/B first, given
where tokens go and which error modes hurt accuracy?

**Method.** Read `docs/analytics/tokens.md` (`w/s3-an-tokens`) and error buckets aligned with
planned `errtax.md` (not yet on `w/s3-an-errtax`; stand-in E2–E8 from PROPOSAL_GATE3,
SPRINT3 targets, tokens context-bloat findings). Drafted five candidate SYSTEM strings plus
context budgets; no API calls. Artifacts on disk (verified 2026-10-14 21:00):
`D:\contextvoice-data\analytics\promptlab-offline\candidates.json`,
`eval_plan_s4.md`, `prompts/B0_baseline.system.txt`, and `prompts/P1–P5*.system.txt`.
S4 run order: P2 → P3 → P5 → P1 → P4.

## Error buckets targeted (errtax stand-in)

| ID | Mode | Sprint evidence |
|---|---|---|
| E2 orthographic | Sound-alike identifier miss | 416/619 plain DEV misses orthographic |
| E4 lexical/missing | Term never in hypotheses | 72/86 fresh Gemini-only wins lack candidate |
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

Baseline production prompt is ~1483 tok (`generative_full`); tokens.md shows −54% possible
with budget trims but ≤~236 ms prefill — **not** enough alone for ≤1.5 s p50; P1/P4 still
worth testing for FA and cacheability.

## Numbers (offline estimates only)

- Prompt sizes from tokens.md trim table + tiktoken shapes for new SYSTEM strings (not re-run).
- Expected private61 gate-surrogate: P5 and P3 aim to cut inherited wrong events; P2 risks
  recall on E4 unless paired with better ASR keyterms (T/U), not prompt alone.

## Product meaning

- **P2 + P3** encode rules the proposal gate already enforces in code; if they win offline,
  merge wording into shared resolver/generative notes (tokens item 1: dedupe instructions).
- **P4** is the default path for latency tier; pair with prefix caching (tokens item 4).
- **P1/P5** trade recall for safety — acceptable only if user review gold confirms ≤1 genuine
  wrong on dev.

## Next steps (sprint 4)

1. Execute `eval_plan_s4.md` on dev split with frozen gate.
2. Land `errtax.md` on `w/s3-an-errtax` and re-tag candidates to committed bucket IDs.
3. Wire `candidates.json` into generative config; one implementation PR, not prompt churn in prod.
