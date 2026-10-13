# ContextVoice sprint 2 — in progress

Sprint date: 2026-10-13. Build stop 21:30 CEST; final report and status must be
merged and pushed to origin/main by 21:50. This draft records work in progress;
pending experiments are not successful measurements.

## Product

Priority order: live T3 conversation context, real human technical speech,
EmbeddingGemma ranking, current LLM/cloud baselines, calibrated abstention and
small-model training, then warm latency and uncertainty review.

Fourteen GPT-6.1 Sol implementation workers use isolated worktrees. T3 data and
the installed app stay read-only. Data, models and experiment outputs stay on D:.

## Starting baseline

Sprint 1 synthetic production-context holdout: raw Whisper 22/234 target hits;
conservative aliases 52/234, context coverage 140/234. Target-selected standin
context reached 129/234. These are historical synthetic results, not new real
speech or live-thread measurements. See [REPORT.md](REPORT.md).

Initial offline suite: 2,018 passes, four D: storage-contract failures from C:
pytest temporary directories, three Windows privilege skips, 54 subtests. The
four affected checks pass with D: basetemp. No source changes were required.

## Sprint results

Real-speech, ranked-context, cloud, decision and training results are pending.
Unmeasured outcomes will be marked explicitly in the final results table.

## Spend

Starting authoritative `contextvoice.llm.spent_usd()` is $2.25649741444, including
any unresolved reservations. Initial sprint paid-call allocations: current models
$3, cloud ASR $4, decisions $0.75. Total ledger cap $20; sprint target <=$15 extra.
OpenRouter is configured. OpenAI key is absent, so its implementation is tested
offline and actual OpenAI inference will be skipped unless configuration changes.

## Next steps

1. Integrate and exercise the live-thread flow with relevant context.
2. Measure paired local/cloud outcomes on human speech without reference leakage.
3. Keep or reject ranking/decision/training changes based on recall, false terms
   and warm latency together.
