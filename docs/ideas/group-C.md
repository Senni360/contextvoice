# Group C: one-shot contextual audio JSON

Work in progress; final results and default recommendation pending frozen evaluation.
Branches: `w/s3-gc-models`, `w/s3-gc-speed`, `w/s3-gc-safety`, `w/s3-gc-summary`.
Group OpenRouter cap $6; guarded allocations models $3, speed $2, safety $1.
All requests use `contextvoice.llm.chat`; payloads and private results remain on D:.
Build stop 22:45 CEST; final summary commit and push by 23:00 CEST.

One call consumes audio plus compact prior context and returns final text with
heard forms, candidate spellings and self-reported confidence for uncertain spans.
The same parsed result supports plain, corrected and `[maybe: ...]` annotation.
This group evaluates that batch path; U owns plain cloud ASR and V owns streaming.

Models and prompt policy freeze on DEV before public or private TEST evaluation.
Private scoring requires independent engine-agreement silver; user gold is pending.
App transcripts and current/future T3 messages never become labels or context.
False insertions and confidence reliability are promotion criteria alongside speed.

Sprint 2 reference: Sol text rewrite 225/237 fresh targets, FA4, WER3.92%,
text-client p50/p95 2.891/4.761s (ASR excluded); Gemini audio 172/237;
Lite 156/237, client p50/p95 1.567/2.083s. These are historical comparisons,
not newly measured paired product Stop-to-composer timings.

The current shared transport accepts only PCM WAV and guarded Gemini/GPT audio
chat models. Opus and other audio-LLM coverage require shared-owner extensions.
Provider cache hits must be observed, and hedge losers remain charged.

Budget-only audit (no audio or cloud):
`D:/contextvoice-data/venv/Scripts/python.exe scripts/group_c_audit.py`.

Final measured rows, commands, safety results and recommendation will replace
this progress marker after lead review.
