# Sprint 4 eval plan (prompt lab) — public summary

Full procedure: `D:\contextvoice-data\analytics\promptlab-offline\eval_plan_s4.md`.

**Candidates.** B0 baseline + P1–P5 in `candidates.json`; SYSTEM text in `prompts/*.system.txt`.

**Phases.** (A) wire config hooks, (B) gate replay on saved outputs, (C) bounded fresh dev
generative runs when approved, (D) select on FA / wrong-events / TermAcc.

**Primary gates.** No strict-FA regression; inherited wrong events ≤ B0 gated; maximize dev
TermAcc; tie-break on smaller prompts (tokens.md trims).

**Errtax.** Re-tag failures when `w/s3-an-errtax` lands `docs/analytics/errtax.md`.
