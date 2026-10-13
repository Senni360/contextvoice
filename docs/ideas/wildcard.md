# Sprint 2 wildcard: fresh validation complete

**Round 2 fresh holdout:225/237, FA4, WER3.92%; controls FA1/WER4/437.**
The winning policy still uses only raw Whisper plus complete preceding-caption context.
Full Sol client mean3.03 s; fast Flash spans161/237 at2.16 s. Neither acoustic
stack improves Sol. Cumulative spend$2.1148/$3.50. See the complete
[round-two report](wildcard-round2.md) and [committed lazy API](wildcard-api.md).

[Validity check](wildcard-validity.md): zero caption/crop overlaps,198 boundary-touch
cases (21 strictly earlier); excluding18 ≥6-gram clips still208/219, FA4, WER3.99%.
No-context raw-only185/237; requested n-best+Parakeet183/237. Memorization0/20
verbatim continuations, which does not rule out pretraining exposure.

## Round 1 preserved evidence

**Frozen TEST: GPT-6.1 Sol corrects 46/58 targets (79.31%), FA0, WER136/1121
(12.13%).** Candidate-only Luna gets 19/58, FA1, WER14.90%; audio Gemini gets
40/58, FA3, WER15.52%. The winner retains every local-baseline hit, gains 27 more,
removes its false term, and saves 31 word errors. All 65 attempts succeed, including
ten controls with 10/10 targets, FA0 and zero word errors. No TEST retuning/retries.

Recommend merging the research harness and an **opt-in generative text correction
adapter** into the lead's hybrid. Leave default activation until a fresh independent
corpus and live request path validate it. The winning method needs neither
Parakeet nor beam alternatives; local Whisper remains the acoustic front end.

Branch/worktree: `w/s2-x-wildcard`, `C:/Users/senni/contextvoice-wt/s2-x-wildcard`.
Artifacts: `D:/contextvoice-data/runs/s2-x-wildcard`. No main merge, shared pipeline
or CLI edits, dependencies, or model downloads. OpenRouter spend **$0.566285025**,
tag `s2-x-wildcard`: 231 reserved/231 settled, zero unresolved reservations. Every
request used `llm.chat(..., budget_usd=2)`.

## Four theories and stopping rules

| Theory | DEV evidence | Decision |
|---|---|---|
| Full-transcript generation, raw Whisper + frozen context | Luna21/66 FA9 WER176/987; Sol33/66 FA10 WER146/987. Candidate-only6/66 FA6 WER176/987. | Promote Sol; one TEST run. |
| Same Sol prompt + Parakeet + true Whisper five-best | Fixed12-clip pilot: single10/14 FA4 WER26/196; ensemble10/14 FA4 WER22/196. | Kill before TEST; no target/FA objective gain. |
| Whisper–Parakeet disagreement routes cloud | Threshold .15: DEV24/66 FA6 WER182/987;30/55 hard clips use cached Gemini. | Survives; one TEST replay. |
| Local context voting across recognizers | DEV12/66 FA9 WER173/987. Hits−2FA ties the local baseline at −6. | Kill before TEST. |

Checkpoint selection used a fixed evenly spaced 12-clip DEV pilot with two controls,
chosen using metadata only. Luna and Haiku5.5 each get 4/14 FA2, with 34/196 and 33/196
word errors. Sol gets 10/14 FA4 WER26/196; its full DEV confirms 33/66. The ensemble
stopping rule was written before its pilot: improve hits−2FA by at least two points
without increasing word errors. It fails. This does not prove ensembles never help.

The generative theory follows [HyPoradise](https://arxiv.org/abs/2309.15701): write
a correction rather than only select an existing candidate. This is zero-shot
inference, not a replication of its trained method. Luna's full-transcript DEV
result and the Sol comparison support investigating output restriction and model
capability. Prompt/context packaging also differ from the local baseline, so the
experiment does not isolate one causal factor.

## Frozen TEST and latency

All headline rows use the same 55 hard real clips, 58 missing lexical targets,
1121 reference words and complete fixed per-clip FA inventory.

| Method | TermAcc | FA | Micro WER | Recorded mean / p50 / p95 |
|---|---:|---:|---:|---|
| Raw Whisper | 0/58 | 0 |189/1121 =16.86%| ASR .441/.427/.589 s, historical GPU stage |
| Code suggestions + Luna |19/58|1|167/1121 =14.90%| Policy1.537/.023/6.163 s, saved ASR excluded |
| Gemini with context |40/58|3|174/1121 =15.52%| Original audio-client3.268/2.143/10.434 s |
| **Generative Sol, single hypothesis** |**46/58**|**0**|**136/1121 =12.13%**| **Fresh text-client4.960/4.658/6.969 s**, saved ASR excluded |
| Disagreement gate + local/Gemini |30/58|3|166/1121 =14.81%| Fresh hybrid E2E **unmeasured** |

The briefing estimated Gemini at about 13 s/clip. The retained paired producer
artifacts instead record mean3.268 s for these 55 clips; this table uses that source
rather than mixing timing cohorts. All LLM client times include network and
old-process ledger-lock waiting, not just model execution. The lead's later
`a23e177` releases the spend lock during HTTP; `4f67aee` adds request-only timing
and provider metadata. These completed runs imported the older client. No new paid
batch or old-call retry followed that update. New-client latency is unmeasured;
do not claim a speed win over Gemini.

The gate sends 27/55 hard clips (49.1%) to cloud, gaining 11 targets over local with
two more false terms and one fewer word error. Its historical stage sum (saved
Whisper + fresh CPU Parakeet + original selected policy/cloud stage) is
3.822/2.944/8.479 s; this is not fresh composed latency. Fresh CPU Parakeet across
all65 TEST clips averages .910 s, p50 .809/p95 1.547 s, excluding model load.
No TEST control crosses the routing threshold or requires a cloud output.

Sol's DEV and TEST controls each retain 10/10 targets, FA0 and WER0/213 and0/184.
The gate preserves the ten TEST controls too. These small controls do not establish
population-wide hallucination safety. FA only covers supplied inventory terms;
WER also checks ordinary wording.

## Measurement and provenance

- Dataset: `D:/contextvoice-data/datasets/s2-hard-human-balanced-technical-v1`.
  DEV 55 clips/66 targets and TEST 55/58, plus ten controls each. A seen-source,
  ASR-error-conditioned stress replay, not a fresh heldout or population accuracy
  study. Publisher captions are not independently listened ground truth.
- Inference sees only raw ASR and existing frozen pre-clip context: weighted top 64
  terms, summary up to 1500 characters, last 4500 characters of prior snippets.
  No new context collection, injected targets, current/future captions, miss
  labels, reference, clip ID or source speaker identity enters a request.
- Generative arms share prompt/context/checkpoint. Beams are true CTranslate2
  `generate(num_hypotheses=5)` from large-v3-turbo, not prompt variants. DEV has
  four or five unique beams. CPU int8 beams average 13.223 s; CPU Parakeet .954 s.
  Two bounded GPU-lock attempts timed out before inference; collection moved to
  CPU with two host threads and existing models. No GPU performance claim.
- Voting replaces an aligned disagreement block of at most six tokens, length
  difference at most two, only with literal context support independently found
  in Parakeet. Other Whisper characters remain unchanged; no insertion/broad rewrite.
- Gate: symmetric normalized word edit distance/max word count. Fixed thresholds
  .05/.10/.15/.20/.25/.30/.40/.50; at most 60% of all DEV clips use cloud. Maximize
  hits−2FA, then minimize word errors/cloud calls. Freeze selects .15. TEST does
  not select the threshold.
- Repository `score_text`: literal case-sensitive bounded target matching,
  distinct false inventory terms per utterance, micro WER. Hard and control
  denominators stay separate. Failures preserve raw and remain in denominators;
  no retry. All generation rows succeed.
- Source/settings freeze: **2026-10-13 17:13:28.643600 UTC** (19:13:28 CEST),
  commit `9d5f6f1`, before new TEST inference. Earlier DEV instrumentation changes
  retain producer hashes. Every saved DEV request was verified against the final
  request builder before adopting the freeze.
- [Frozen policy](wildcard.freeze.json), [portable score summary](wildcard.results.json).
  Full prompts, responses, acoustic caches and the re-score audit stay on D:.
  The audit re-scores every output, reproduces the supplied baselines, and finds
  zero saved-metric mismatches. Paired Sol versus local: 27 gains, zero target
  losses, zero new false terms, one false term removed, 31 fewer word errors.

Key files under the run root:

- `test-single-v2.jsonl`, `.summary.json`, `.policy.json`: winning 65-row run.
- `test-gate.jsonl`, `.summary.json`: one frozen quality replay.
- `dev-single-v1.jsonl`, `dev-single-v2.jsonl`, `dev-multi-pilot.jsonl`,
  `dev-vote.jsonl`, `ensemble-pilot-rule.json`: DEV and killed theories.
- `dev-acoustic.jsonl`, `test-acoustic.jsonl`:65/65 recordings each; TEST omits
  the killed beam pass.
- `audit.json`, `audit.log`: scoring, paired gains/losses, stage scopes, packages
  and LF-normalized input/output hashes.

Audit SHA256 (raw bytes):
`1c54093fa409f7160d3373a3e29dec6a6a57533092bc5f10a989f852150ba106`.
Frozen harness LF-normalized SHA256:
`843ba2306bd85eaeb4042871451b177938279a2b976e3e1fe4a41b6c759c163d`.

## Run and integrate

```powershell
Set-Location C:/Users/senni/contextvoice-wt/s2-x-wildcard
$env:PYTHONPATH = "$PWD/src"
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
# Existing runs resume without repeating recorded calls; TEST registry prevents
# different settings/output names. Do not create another TEST run.
& $python scripts/wildcard_s2.py generate --split test --theory single --model openai/gpt-6.1-sol --run v2
# Offline audit; no calls or inference:
& $python scripts/wildcard_report.py
& $python -m pytest tests/wildcard --basetemp D:/contextvoice-data/tmp/s2-x-wildcard-check -q
& $python -m ruff check scripts/wildcard_s2.py scripts/wildcard_report.py tests/wildcard
```

A new corpus needs a new run root and DEV/freeze sequence. Do not overwrite this
freeze or tune on these TEST outcomes and call the next score heldout again.

Integration is lead-owned; no shared-file edits or change requests from this worker:

1. Wrap `messages(raw)` with
   `raw={"heard_text": transcript.text, "context": dataclasses.asdict(ctx)}`.
   Call `llm.chat` using frozen `SYSTEM`, `SCHEMA`, `openai/gpt-6.1-sol`, low
   reasoning, temperature 0, max_tokens=2048, caller budget/tag. Validate the sole
   nonempty string `transcript` field; preserve raw on failure and heard text
   separately for attribution. A candidate-only schema removes the tested ability
   to recover absent words.
2. Expose an explicitly selected adapter/request opt-in in the lead's hybrid,
   with timing/provider metadata from the new client. Placement/routing on only
   uncertain clips needs new DEV calibration; this composition is unmeasured here.
   This worker does not edit the shared pipeline/CLI or verifier contracts.
3. The cheaper gate can consume
   `disagreement(whisper_text, {"parakeet":{"text": text}})` after GPU release,
   with .15 for this frozen diagnostic. Keep local below threshold, ask cloud
   above it. Whole-clip disagreement misses shared errors: ten fewer TEST targets
   than all-cloud Gemini.
4. Merge research scripts/tests/docs now. Verify an independent human corpus,
   ordinary dictation controls, and fresh request latency before default activation.

Six offline tests pass (label/metadata isolation, normalization, bounded changes,
literal boundaries, preservation); scoped Ruff passes. New deps: none. Shared-file
requests: none. Work is committed only on `w/s2-x-wildcard`, with no main merge.
