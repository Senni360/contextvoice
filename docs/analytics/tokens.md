# Token and prompt audit (`tokens`)

**Question.** How big is every LLM and audio-LLM prompt in ContextVoice, where do the
tokens go, and how much latency can smaller prompts actually buy?

**Method.** Extracted each prompt template from `src/` on `main` and from the sprint-3
branches (`git show`, chiefly `w/s3-gc-models` for the one-shot audio-LLM). Counted tokens
with `tiktoken` `o200k_base` (falls back to chars/4), split into instructions / context
terms / prior messages / transcript / schema. Read the spend ledger
(`src/contextvoice/llm.py` → `RUNS_DIR/spend.jsonl`) for actual prompt+completion tokens and
cost per model and per tag. The ledger records tokens and cost but **no latency**, so latency
comes from `runs/s3-*/**/records.jsonl` and one controlled benchmark. No API calls; no keys or
request text printed. Script: `scripts/analytics/token_audit.py`; raw output:
`D:\contextvoice-data\analytics\tokens\audit.json`.

## Prompt token map (tiktoken, representative payload at configured limits)

| template | model | branch | instr | terms | prior | transcript | schema | total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `resolver_rich` (rich resolver) | any chat | main | 515 | 946 | 873 | 248 | 24 | **2606** |
| `lexical_choice` (controls) | any chat | main | 669 | 1830 | – | 36 | – | **2535** |
| `synth_data` (offline builder) | gemini-2.5-flash-lite | main | 122 | 352 | 1249 | – | – | **1723** |
| `generative_full` (Sol) | gpt-6.1-sol | main | 128 | 143 | 1162 | 24 | 26 | **1483** |
| `openrouter_stt_chat` | gemini-* | main | 67 | 290 | – | – | – | **1317** |
| `gemini_audio_asr` | gemini-3.8-flash | main | 89 | 245 | – | – | – | **1294** |
| `oneshot_audio_spans` | gemini / gpt-audio-mini | gc-models | 128 | 66 | – | – | 137 | **1291** |
| `decision_llm` (keep/sub/ask) | any chat | main | 154 | 121 | 863 | 34 | – | **1172** |
| `decoder_rescore` | gpt-4.1-mini | main | 78 | 852 | – | 241 | – | **1171** |
| `fast_audio_full` | gemini-2.5-flash-lite | main | 89 | 66 | – | – | – | **1115** |
| `fast_audio_short` | gemini-2.5-flash-lite | main | 42 | 66 | – | – | – | **1068** |
| `decoder_spans` / `decoder_experiment` | gpt-4.1-mini | main | 80/67 | 852 | – | 29 | – | **961/948** |
| `incremental_flash` (Flash) | gemini-3.1-flash-lite | main | 577 | – | – | 56 | 24 | **657** |
| `generative_spans` (Sol) | gpt-6.1-sol | main | 173 | 118 | 201 | 21 | 26 | **539** |
| `typesafe_decision` | jev-1.13.0 | main | 96 | 323 | – | 60 | – | **479** |
| `intent_eval_annotation` | gpt-6.1-sol | scripts | 177 | – | 166 | 13 | 32 | **388** |
| `annotation_agent` (agent mode) | – (shown to agent) | main | 86 | – | – | – | – | **86** |

Audio rows include `audio = 32 tok/s × 30 s = 960` (Gemini). Every template is far below the
10 k per-request budget; the largest synthetic prompt is 2.6 k. Two entries sit outside the
product runtime: `intent_eval_annotation` lives in `scripts/` and reuses `AGENT_INSTRUCTION`;
`synth_data` is the offline training-data builder.

## Actual usage from the ledger (14,846 rows)

Net recorded spend **$8.27** (includes outstanding reservations); settled provider cost
**$6.74**. Top models by settled calls:

| model | calls | median prompt | median completion | cost |
|---|---:|---:|---:|---:|
| openai/gpt-6.1-sol | 1226 | 568 | 45 | $2.91 |
| openai/gpt-4.1-mini | 1143 | 538 | 16 | $0.34 |
| google/gemini-3.8-flash | 1124 | 442 | 22 | $0.67 |
| google/gemini-2.5-flash-lite | 831 | 407 | 25 | $0.12 |
| openai/gpt-6-luna | 678 | 1358 | 40 | $0.14 |
| anthropic/claude-sonnet-4.5 | 297 | 1294 | 240 | $2.04 |

Per-tag medians confirm the map: `resolver-models` 1248, `resolver-controls` 1114,
`s3-w-intent` (Sol intent) 829, `resolver` 673, `s2-x-wildcard` (Sol generative) 527,
`s3-gc-models` (one-shot) 525, `s3-v-fast` (Flash incremental) 442, `s2-fast-audio` 350.
Real prompts sit **well below** the synthetic maxima above, but the *shape* (instructions +
context dwarfs transcript) holds.

## Where the bloat is

1. **Duplicated resolver instructions.** `resolve/resolver.py` (`RICH_SYSTEM_NOTE`, 515 tok)
   and `resolve/generative.py` (`SYSTEM`, 128 tok) describe the same task twice. The rich note
   also states the empty-heard rule twice (mid-note and again at the end) — pure duplication.
2. **Oversized context in `resolver_rich`.** 64 terms each carrying up to 4 spoken forms
   (946 tok) plus up to 8 raw snippets (873 tok) = 1819 tok of context, larger than
   `generative_full`'s whole prompt. Terms are also duplicated across terms and snippets.
3. **`generative_full` prior text.** `prior_text[-4500:]` = 1162 tok, the single biggest block.
4. **Audio prompts are audio-bound.** Text is 42–89 instruction + ≤290 context tokens; the
   audio alone is ~960 tok for 30 s. Text trims on ASR paths are rounding error.
5. **Verbose schema on the one-shot path.** `oneshot_audio_spans` spends ~137 tok on strict
   JSON Schema framing for a 3-field result.
6. **`annotation_agent`** is only 86 tok and is emitted once per thread — not a problem.

## Proposed trims and expected reduction

| variant | baseline | trimmed | saving | est. latency saved\* |
|---|---:|---:|---:|---:|
| `resolver_rich` (dedupe note, terms 64→20/1 form, drop snippets) | 2582 | 829 | −68 % | 88–526 ms |
| `generative_full` (summary 1500→500, terms 64→24, prior 4500→1500) | 1457 | 672 | −54 % | 39–236 ms |
| `incremental_flash` (terms 32→12, summary 350→200 B, prior 1200→400 B) | 633 | 351 | −45 % | 14–85 ms |
| `generative_spans` | 513 | 513 | 0 % | – |

\* Prefill band 0.05–0.3 ms/prompt-token; see caveat. The deduped note alone drops the
resolver instruction from **515 → 102 tok**.

## Latency reality check (the part that matters)

- **Controlled trim:** `s2-fast-audio` full (1024 max out) vs short (512 max out), same model
  and same 48 terms: request p50 **1005 → 1000 ms**. Removing instruction+summary text *and*
  halving output tokens moved latency by ~5 ms.
- **Within-model slope:** cached decoder calls give **0.10 ms/prompt-token, R²≈0.00** — no
  usable prompt-length signal at these sizes.
- **Measured anchors (p50 request):** gpt-oss-120b 409 ms, gemini-3.1-flash-lite 1277 ms,
  haiku-5.5 1714 ms, gemini-3.8-flash 1911 ms, gpt-6.1-sol 2330 ms.

So **prompt size is not the main latency lever** on this product. Fixed overhead, model tier,
output length and audio duration dominate. Trimming 1–2 k prompt tokens buys at most a few
hundred ms of prefill; it is worth doing for cost, TTFT, cacheability and lower risk, not for
the ≤1.5 s p50 target on its own.

## What it means for the product / next steps

1. **Consolidate the two resolver instruction sets** into one shared note; delete the
   duplicated empty-heard rule (≈ −200 instr tokens, less drift).
2. **Trim the rich resolver** to terms 64→20 with one spoken form and drop raw snippets
   (prior already summarised): −68 % prompt with no format change.
3. **Trim `generative_full`** prior_text 4500→1500 and summary 1500→500: −54 %.
4. **Enable prefix caching** for the Flash incremental path (`cache_prefix=True`): its system
   message is identical across updates, so re-prefill is pure waste.
5. **Leave audio prompts alone** beyond keeping the short policy (`max_context_terms=16`);
   cut audio seconds instead.
6. **Instrument latency:** add `latency_ms` to the ledger settle row so the next audit can
   measure tokens-vs-latency directly instead of inferring it.
