# Model watch (an-modelwatch)

Question: which OpenRouter models relevant to dictation (ASR, audio-chat,
fast correction LLMs) appear, disappear, or change price — and what is missing
from the sprint-3 ASR catalogue (`docs/ideas/m-openrouter-asr.md`, branch
`w/s3-m-research`)?

Method: `scripts/analytics/model_watch.py` fetches only the FREE public
metadata endpoints (no key, no spend): `GET /api/v1/models` and
`GET /api/v1/models?output_modalities=transcription`. It buckets models into
`transcription` (25), `audio_chat` (audio input, 31) and `correction_llm`
(cheap ≤$0.60/1M in or flash/lite/mini/haiku/turbo family, 213), stores a dated
compact snapshot in `data/model_watch/`, diffs vs the previous snapshot
(new/removed/price/context changes), and writes `report-<date>.md` with params
(context length, pricing, response_format/tools/audio flags). Note: STT
`prompt` prices are USD per audio second, not per token.

Numbers (seed snapshot 2026-10-14, 487 models): all 35 memo model ids still
present, none removed, none dropped by watch filters. Snapshot corroborates the
memo's Microsoft mis-scaling flag (`mai-transcribe-2` $0.10/s,
`mai-transcribe-1.5` $0.36/s — probe one call and check `usage.cost` first).

Gaps to add to the memo catalogue (all audio-relevant, all support
`response_format`+`tools` unless noted):
- `google/gemini-2.5-flash` ($0.30/1M) and `gemini-2.5-pro` — memo lists only
  the lite tier; the standard flash is the obvious accuracy-vs-lite arm.
- `google/gemini-3-flash-preview`, `3.1-flash-lite-preview`,
  `3.5-flash(-lite)`, `3.6/3.7-flash`, `3.1-pro-preview`, `4-argon` — newer
  Gemini audio rungs; `3.5-flash-lite` ($0.30/1M) is the cheapest current rung.
- `openai/gpt-audio-mini` (ctx 128k, $0.60/1M in, response_format+tools) —
  cheapest OpenAI audio-chat correction arm.
- `xiaomi/mimo-v2.5`, `mimo-v2.6-pro`, `mimo-v2.6-pro-ultraspeed` ($0.14/1M in
  for v2.5/flash) — memo has only v2.6-flash.
- `thinkingmachines/inkling` + `:free` variants of `inkling`/`inkling-small`
  — free benchmark arms (no `response_format`).
- `fish-audio/transcribe-1-pro` — named in memo row 23 but not backticked.
- Correction step, per sprint brief §V (`Haiku 5.5`, GPT fast tiers):
  `anthropic/claude-haiku-5.5` ($0.10/1M, response_format),
  `openai/gpt-5-mini/nano`, `gpt-4.1-mini/nano`, `qwen/qwen3-coder-flash`,
  `bytedance/seed-*-flash/mini/lite`, plus `:free` arms (`gemma-4-26b/31b`,
  `nemotron-3-super/ultra`, `lfm-2.5-2.6b`).
- `typesafe/jev-router` (audio-in, variable price) — relevant to workstream Y.

What it means: the memo's 25-model STT bake-off list is complete and current;
the audio-chat ladder and correction-LLM bench have since grown, with the
cheapest new rungs (3.5-flash-lite, haiku-5.5, gpt-audio-mini) directly serving
the ≤1.5 s Stop→text target.

Next steps: U/V workers add the rows above to their bake-off shortlist; M owner
merges the gap rows into the memo (I cannot edit `w/s3-m-research`).

Weekly run (from repo root, free call, <30 s):
`D:\contextvoice-data\venv\Scripts\python.exe scripts/analytics/model_watch.py`
then commit the new `data/model_watch/snapshot-<date>.json` and
`report-<date>.md`. Offline: `--input cached.json` with `{chat:[...],stt:[...]}`.
Tests: `pytest tests/modelwatch --basetemp D:\contextvoice-data\tmp\mw-<run>`.
