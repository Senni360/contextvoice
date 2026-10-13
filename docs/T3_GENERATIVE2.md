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
Results pending. Public 225/237 Sol result is a separate public evaluation;
it is not evidence for private-message generalization.
