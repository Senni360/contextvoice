# T3 generative sprint 2 handoff

READY: branch `w/s2-live-gen`, base `0e0467`. Existing product API is
`contextvoice.resolve.generative.resolve_generative` / `GenerativeResolver`.
Root owns CLI/pipeline integration. This worker adds only evaluation tooling.

Frozen policies: full `openai/gpt-6.1-sol`; fast text
`google/gemini-3.8-flash`, `mode="spans"`. Both use public frozen prompt/schema,
temperature 0, low reasoning, output_tokens 2048, timeout 60; spans retain
low_word_prob .75 and window_padding 2. No private fitting or prompt adjustment.

Use `GenerativeConfig(tag="s2-live-gen", budget_usd=1)` and explicit
`allow_cloud=True`. Primary evaluation pairs saved raw ASR with saved NEW
semantic64 strictly prior context. No audio transmitted, ASR/GPU work, invented
alternatives, or current-reference context injection. Frozen 61 messages,
85 labels and 25 controls remain in denominators. Failures retain heard exactly.

Private inputs, requests, outputs, FA alignments and review stay on D:.
Private v7 primary run complete: 36 positive messages/85 labels, 25 controls,
18 threads, four projects, eight synthetic voices. These are actual written user
messages rendered with TTS, not real human recordings. No current reference,
target labels or message identity enters the requests.
Semantic64 literal term coverage is only7/85:78 targets absent. Eighteen messages
have empty context term lists and contain48 targets; all remain scored. Sol
recovers49/78 absent-list targets versus raw26/78; this alone does not isolate
the effect of prior snippets versus general model knowledge.

| Frozen method | Hits/85 | Strict FA | Written WER errors/1971 | Control FA; errors/690 |
|---|---:|---:|---:|---:|
| Saved raw ASR |30|20|223|8;61|
| Cleaned prior hints |34|21|220|6; baseline saved|
| Semantic64 prior hints |36|21|212|6; baseline saved|
| Existing production pipeline |37|21|210|6;67|
| Full Sol, raw input + semantic64 prior |55|33|151|13;38|
| Flash spans, raw input + semantic64 prior |43|29|170|11;38|
| Secondary full Sol, semantic64 hinted input |54|34|136|10;39|
| Secondary Flash spans, semantic64 hinted input |50|34|148|10;42|

All 61 Sol outputs succeed. Flash has 45 successful paid requests and 16
no-uncertainty skips; one identical no-call request is reused and separately
scored. Both retain all 61 messages/85 targets/25 controls. No failures, retries,
unknown kept outputs or unresolved provider reservations. Primary spend $0.1958345.

| FA diagnostic (strict headline unchanged) | Raw20 | Production21 | Sol33 | Flash29 |
|---|---:|---:|---:|---:|
| Case-only written/spoken variants |15|14|17|18|
| Complete written/spoken-form normalization |1|4|3|2|
| Embedded word-boundary formatting |1|1|1|1|
| Genuine wrong term under alternative normalization |3|2|12|8|

Reviewed all 21 production FA events with written and frozen TTS references and
word alignments; private event details stay on D. The 19 formatting/case events
are legitimate reference content, not new words. The remaining two are genuine
ASR substitutions already present in raw; production adds no new genuine wrong
term and removes one raw wrong substitution. Its four strict FA additions are
spelling/form variants. Public examples include Gemini/LLM/GPU casing and
EmbeddingGemma spoken-form joining. Private identifiers remain private. The
explicit users/docs/models common-word probe found no case-only events for those
words; do not describe all case artifacts as common English.

Sol has eight genuine substitutions/four insertions: two inherited raw errors,
ten newly generated wrong terms. Flash has seven substitutions/one insertion:
three inherited, five newly generated. Public wrong-term examples include
Sol/Claude/Gemma; complete snippets/identifiers stay on D. Controls acquire five
genuine wrong events with Sol and two with Flash versus zero in production.
This increase is not a metric artifact. Strict additions/removals versus raw:
Sol16/3, Flash10/1; target gains/losses: Sol29/4, Flash14/1.

Measured HTTP mean/p50/p95 seconds: Sol4.932/4.654/9.542 (61); Flash2.721/1.893/8.878
(45). Resolver client: Sol5.284/4.968/9.816 (61), Flash2.267/1.898/7.580 (60 timed
rows; reused no-call row excluded). Transport/provider/model/tier fields are
retained when supplied. This excludes saved ASR/context and product delivery;
no E2E or intrinsic provider compute latency is claimed. Neither meets 1.5s.

Alternative frozen-spoken WER diagnostic: raw285/2062, production296/2062,
Sol265/2062, Flash261/2062. Written WER above remains the headline.

Run `scripts/t3_generative_s2.py freeze`, then `run`, `analyze`, `accounting` with
the shared Python, own-src PYTHONPATH and main CONTEXTVOICE_ENV. Defaults point to
the private D artifacts: frozen requests/inventory, append-only calls/rows,
summary, accounting, private FA alignments/manual review, and safe cause counts.
`run` resumes without repeating claimed requests. Secondary input uses
`--input-view new-embedding64`, a separate `--output`, and `run --reuse` pointing
at the primary output; identical paid call keys are reused, never repeated.

Public 225/237 Sol remains a separate public evaluation with its memorization
check pending. It does not transfer unchanged to this private message set.
Optional hinted-input secondary has distinct `*-hinted` labels and preserves the
same 61/85/25 denominators. Sol39 new requests/22 identical receipts reused;
Flash33 new requests/28 receipts reused (46 successful outputs,15 skips). New
calls only: Sol HTTP mean/p50/p95 5.526/4.702/9.971s; Flash2.761/1.894/7.574s.
Reused timing/cost is null/zero; secondary timing is not a full-cohort benchmark.
Hinted Sol FA34 =17 case +4 form +1 boundary +12 genuine; hinted Flash FA34 =18
case +4 form +1 boundary +11 genuine. Strict metric remains34 in both arms.
Hinted Sol's genuine edits are9 substitutions/3 insertions; Flash10/1. Secondary
does not change the primary policy or justify a private-selected new default.
Hinted Sol/Flash have4/2 genuine control wrong terms respectively.

Final cumulative tag spend including reservations **$0.3410235/$1** across all178
paid requests; all178 settled, zero unresolved or rejection releases, no retry
or duplicate paid call key. Global spend was about$7.30 including other workers,
below the$15 target/$20 cap. No private audio was read/uploaded for this task;
no ASR, GPU or new model allocation. Existing T3/app data remained untouched.
Offline verification: 24 tests pass; scoped Ruff passes. No new dependencies or
shared-file change requests. Root owns CLI/pipeline integration and merging.
