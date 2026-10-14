# Group C: one-shot contextual audio JSON

**Recommendation: do not make one-shot the default.** Retain the existing path.
The tested one-shot path is faster than the historical Sol text stage, but less accurate
and its confidence does not justify automatic uncertainty suppression. This batch experiment is separate from U's ASR bake-off and V's streaming work.

## Frozen primary TEST

DEV selected `openai/gpt-audio-mini`, 16 ranked terms, temperature 0, 1,024 output
tokens, 35 s timeout, prompt-requested JSON with exact unique substring anchors.
Local validation converts anchors to final-text offsets and deduplicates exact
candidate copies without folding case. Freeze and source hashes precede TEST.
All 320 planned clips finished. Failed outputs score empty, retaining all target
and word denominators; no saved-ASR fallback or retry receives credit. These public
hard cohorts were selected for local ASR misses; captions are not listened gold.

| Cohort | Valid / clips | Targets | Strict inventory FA | WER | Stop→parsed p50 / p95 s |
|---|---:|---:|---:|---:|---:|
| fresh219 hard |212/219|165/237|18 observed|633/4904 = 12.91%|1.993 / 3.147|
| fresh controls |20/20|24/24|1|16/437 = 3.66%|1.737 / 2.542|
| balanced TEST55 hard |55/55|43/58|1|178/1121 = 15.88%|1.724 / 2.658|
| balanced controls |10/10|10/10|0|5/184 = 2.72%|1.806 / 2.216|
| private contextual TEST |16/16|unmeasured|unmeasured|unmeasured|1.990 / 3.150|

Independent lead and safety rescoring reproduce the public totals. Historical
Sol: fresh 225/237, FA 4, WER 192/4904 = 3.92%; balanced 46/58, FA 0,
WER 136/1121 = 12.13%. Paired target gains/losses are fresh 2/62, balanced 5/8.
Sprint 2 Gemini 3.8 achieved 172/237; Lite 156/237 at about 1.5 s.
Sol fresh text-stage p50/p95 was 2.891/4.761 s, excluding ASR: this is not a newly
paired full-pipeline timing comparison. Our wall clock includes context/audio
read, PCM WAV/base64, spend guard, HTTP, validation and rendering; it simulates
Stop on existing files, excludes composer delivery, and reports successful JSON
latency separately from failures. FA outside supplied inventories is unmeasured;
the seven failed fresh responses have no scored raw-output FA.

## Context, models and speed

Context is ≤2,200 UTF-8 bytes, with no references, app transcripts, clip IDs or
current/future messages. Private messages must precede recording-start minus 5 s;
thread association is provisional. Public context is prior lecture/meeting text.
Private DEV: terms-only 16/304 word errors versus terms+messages 20/304 on the same
seven OpenAI-excluded silver references; two clips unlabeled, user gold absent.
Exact duplicate-candidate normalization was replayed offline on DEV, with no new
inference timing. Public Mini DEV hard hits: terms 4/7, messages 4/7, spoken forms 3/7.
Schema-constrained Gemini DEV: Lite 4/7 (~16.95 s), Flash 3.8 2/7 (~2.80 s);
Pro six 35 s timeouts; GPT audio four non-JSON answers. Small pilots are not TEST.
Supplemental DEV, after primary freeze: Flash 3.5 5/7 hard hits, 8/8 valid, 15.52 s;
Argon 3/7, 7/8 valid, one timeout, 3.39 s. Neither changes the frozen TEST selection.
Catalogue M plus live metadata verified seven guarded audio routes. Voxtral,
Qwen, MiMo, Inkling, Muse, Nemotron and Perceptron are blocked by current guard
coverage; this is not evidence that their providers cannot perform the task.

Speed DEV uses six hard clips/seven targets plus two controls, terms+messages:
base 8/8 valid, 6/9 total hits, FA 0, 15/148 word errors, p50/p95 1.875/2.151 s.
Short prompt without explicit JSON: 0/8 valid; explicit-JSON short: 7/8, 36 errors.
Trim-only: 8/8, 16 errors, 1.790/2.634 s; cache-only: 8/8, 16 errors, 1.716/1.929 s.
Hedge Mini+Flash: 8/8, 16 errors, first-valid 1.732/1.859 s; synchronous return
p50 14.483 s while the paid loser drains. Both calls remain charged.
No observed cache hits; small changing live context did not demonstrate a cached
prefix. [Provider caching documentation](https://openrouter.ai/docs/guides/best-practices/prompt-caching).
Base was frozen on DEV validity, targets/FA, WER, then latency, before 48 TEST clips:
balanced hard 8/12, FA 1, 30/204 errors, 12/12 valid, 1.833/2.396 s;
fresh hard 9/13, FA 2, 60/308 errors, 11/12 valid, 1.979/2.264 s;
eight controls 9/9 targets, FA 0, 2/166 errors; private 16/16 valid, 1.730/4.023 s,
accuracy unmeasured. This smaller messages-context experiment does not rescue the
full primary failure. Recovered runs use one concurrent clip; hedges use two calls.
Offline 65-clip Opus/Ogg 16 kHz mono 16 kbps reduces bytes 94.02%, encoding
p50/p95 138/313 ms; trimming removes 6.25/669.70 s, costs 4/12 ms.
Live Opus is blocked by the PCM-WAV-only guard: no measured network speedup.

## Strict safety and annotated mode

The canonical 632 text traps (68 Dutch-mixed) validate STRICT scoring: 632/632
identity rows preserved, 302/302 mutations detected, including 254 case-only flips
such as rust→Rust. They lack audio and are scorer tests, not model audio trials.
The 30 public audio controls above acquire one inventory FA and 21/621 word errors.
Confidence is for the chosen final span, not necessarily the first candidate.
Fresh hard caption-alignment proxy: 137/373 compatible chosen spans, mean confidence
0.985, Brier 0.6092, ECE 0.6175; flags cover 516/963 strict error units including omissions.
Captions are not listened gold; this proxy is not acoustic or formal span calibration.
Formal external/gold calibration n=0; private TEST independent silver coverage 0/16.
Candidate-oracle containment adds zero targets on either full public hard set.
The renderer supports corrected final text, heard restoration only at declared
spans, and heard text followed by `[maybe:["candidate", ...]]`. It preserves case
and escapes candidates; plain is not independent ASR. Keep annotation explicit
in any experimental opt-in, and do not treat self-confidence as calibrated.

## Reproduction and disposition

Accounted spend $1.28390225 / $6: $0.39029855 settled + $0.89360370 unresolved
(ten reservations). All calls use `contextvoice.llm`; tag caps models $3/speed $2/safety $1.
Data, immutable attempts/freezes and detailed audits: `D:/contextvoice-data/sprint3-groups/C/`.
Offline: `group_c_audit.py`; `group_c_compare.py` with dataset, saved predictions
and D: output arguments; `group_c_safety.py audit-models|audit-speed-recovery|controls` in `scripts/`.
74 exact-file tests and scoped Ruff pass: anchors, renderers, provenance, failures,
STRICT case flips and budget accounting. No local models, GPU, servers or
shared transport/product default changes. Branches `w/s3-gc-{models,speed,safety,summary}` are pushed;
no main merge. Next: independent private TEST votes/user gold, paired product
timings, and shared-owner guarded transport/model coverage before another freeze.
