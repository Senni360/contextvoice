# Sprint 3 proposal gate

`contextvoice.resolve.proposal_gate.gate(raw, proposed, ctx=None, acoustic=None,
config=None)` returns `GateResult`. It performs no cloud calls or GPU work.
Pass a string or `Transcript` as raw and **strictly preceding** `ContextBundle`
or mapping as context. Current/future sent messages and labels are excluded.

`result.text` applies accepted edits; `result.rejected` retains alternatives for
W. Each decision has `span.start/end` character offsets into raw text,
`span.proposed_start/proposed_end` into the proposal, heard/proposed strings,
accepted/reason, phonetic distance, context support and acoustic status.
Edits are disjoint; multiword replace operations are atomic. Independent safe
edits survive beside rejected ones. Whitespace outside edits stays as heard.
Text-bearing fields are excluded from repr. `to_dict()` contains private text:
write it only under `D:\contextvoice-data`, never to logs or git.

Case/identifier formatting and trailing sentence punctuation are accepted
without G2P/audio. Semantic path/operator/apostrophe/decimal changes abstain:
G2P discards their distinguishing marks. Other nonempty replacements use the
existing eSpeak phonemizer and feature-weighted normalized phone edit distance.
Prior term/spoken-form or prior snippet spelling supports the known threshold;
context never substitutes for sound evidence. Unknown spellings face a stricter
threshold. Unsupported/long changes retain heard text. Identical homophones
remain an unresolved semantic risk; this gate is not a calibrated safety proof.

Optional `acoustic(ProposalSpan)` returns `AcousticEvidence` or a mapping with
`accepted: bool | None`, `measured: bool`, `audio_mean_delta: float | None`.
The callback owns exact-span audio/time alignment and `gpu_lock()` for GPU use.
When supplied, semantic edits require measured positive evidence; negatives
veto, missing/unmeasured/error/invalid payloads abstain. Positives relax the
phone limit and can support insertions/deletions. They do not override structural
or span-size guards. Case/form edits skip the callback. No exception text or
extra callback fields is retained. Scores/distances are not probabilities.

Threshold provenance: initial engineering defaults **0.22 known / 0.12 unknown /
0.40 measured acoustic**, maximum 12 tokens, English G2P. These inherited values
were frozen and checked on authored public fixtures before private replay.
There is no private-test threshold search or review-based tuning. Fixtures live
in `tests/proposal_gate/public_dev.json`; output records the fixture SHA256.

From the assigned worktree, in PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/proposal_gate -q --basetemp D:\contextvoice-data\tmp\s3-s-gate-tests
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_replay.py --mode public-dev
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_replay.py --mode private61
```

Replay outputs: `D:\contextvoice-data\runs\s3-s-gate`.
The private61 replay uses saved Sol/Flash and frozen raw/prior context only,
without ASR/audio/cloud/GPU calls. Written-reference accuracy and survival of
inherited wrong-event diagnoses are **retrospective synthetic diagnostics**.
They do not establish genuine wrong counts on real user voice. References and
the old diagnoses enter only post-gate scoring, never the gate itself.

For actual R/U proposals, prepare JSONL records with `id`, `arm`, `raw_text`,
`text` (proposal), `context` (bundle), `context_scope: "strictly_prior"`, `split`
and `label_tier`. Then run:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_replay.py --mode records --input D:\contextvoice-data\runs\s3-s-gate\prepared.jsonl --output D:\contextvoice-data\runs\s3-s-gate\real
```

`records.jsonl` supplies `id/arm/text` for U's saved-output gold rescorer and the
review pack; `gate` preserves rejected alternatives. Real-record replay reports
changes/abstentions only. Silver accuracy requires independent agreement labels;
genuine wrong changes remain unmeasured until explicit user review. Reported
gate timings are CPU component measurements, not Stop-to-editable latency.

## Measured offline results

First artifact: `4a8c821`. Public development fixtures: **20/20** expected
outputs; focused initial tests: **38 passed**, expanded contract/language tests:
**59 passed**; proposal/resolve/wildcard/phonetics regression **194 passed**.
Saved private61 with unchanged engineering distance thresholds
and the final public-fixture structural guard:

| Synthetic retrospective arm | Targets /85 | Strict FA | Written errors /1971 | Inherited diagnosed events surviving |
|---|---:|---:|---:|---:|
| Raw | 30 | 20 | 223 | not rescored |
| Sol saved | 55 | 33 | 151 | 12 before gate |
| Sol gated | 45 | 21 | 185 | 2/12 |
| Flash saved | 43 | 29 | 170 | 8 before gate |
| Flash gated | 34 | 21 | 203 | 3/8 |

**The ≥50 retained Sol-target objective is unmet.** Surviving diagnoses count
exact inherited term occurrences, not a fresh semantic review. User-voice
genuine wrong changes remain unmeasured. No thresholds were changed after this
replay. Final gate CPU p50/p95: Sol 0.244/2.218 ms, Flash 0.126/3.150 ms (61 each,
cached process after public fixture initialization). No E2E latency claim.
No cloud calls, GPU work or spend. Rejected alternatives remain available to W.
The first replay retained 44 Sol targets; a public numeric/internal-punctuation
safety regression fix changed the final result to 45, without threshold tuning
or inspecting private failed spans. Both checkpoints are committed.

## Contextual corpus and languages

The revision-3 steer requires actual R evaluation on context-bearing clips only.
`scripts/proposal_gate_corpus.py` verifies nonempty prior messages and strict
cutoff timestamps, excludes clips without prior context and never fabricates a
future thread. It consumes U saved records with `id/arm/engine_family/text/status`
and a copied R manifest. Raw and current-app baselines are separate runs:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_corpus.py --records D:\contextvoice-data\runs\s3-u-eval\records.jsonl --raw-arm app-original
# Current-app comparison: specify the published postprocessed arm separately.
# A saved unhinted ASR arm can also be selected as --raw-arm.
```

Derived records preserve source-family and upstream dependencies in
`reference_exclude_families`, set `reference_vote=False`, and retain failed/missing
proposals in denominators. U's independent silver scorer can consume the
combined ASR and derived JSONL; future gold rescore uses the same saved outputs.
Saved gate timing is a CPU component, never audio encoding/upload/HTTP timing.

`GateConfig(language="auto")` provides a transparent heard-text function-word
English/Dutch heuristic (`detect_clip_language`), suitable for product callers.
Corpus replay honors published R language hints when available, otherwise uses
that heuristic, and records detector provenance. Dutch uses Dutch eSpeak;
mixed/unknown clips abstain on semantic phonetic edits. Safe case/form remains
available. Report strata separately; these language flags are not human gold.
The private61 engineering English policy and diagnostic above stay unchanged.

Actual R **raw → unchecked current-app postprocessing** replay now measured on
396 context-bearing clips (362 dev, 34 frozen date-test), excluding 320 without
prior context. There are 391 successful raw/post pairs and five missing-raw
failures retained. This is a change/abstention diagnostic, not silver accuracy:

| Split / language heuristic | Clips | Changed | Accepted / rejected spans | Gate CPU p50 / p95 ms |
|---|---:|---:|---:|---:|
| Dev English | 289 | 143 | 395 /1162 | 0.360 /4.535 |
| Dev Dutch | 52 | 28 | 51 /120 | 0.612 /2.654 |
| Dev unknown | 21 | 4 | 4 /6 | 0.044 /0.347 |
| Test English | 27 | 18 | 61 /134 | 0.420 /2.695 |
| Test unknown | 7 | 1 | 2 /0 | 0.043 /0.080 |

No mixed clips were identified by R's heuristic; no Dutch clips were eligible
in the frozen contextual test cohort. Five failures belong to unknown-language
clips and remain included. Context-thread association is timestamp inferred,
not independently verified focus; all included messages are strictly earlier.
Private records: `D:\contextvoice-data\runs\s3-s-gate\real-app\records.jsonl`.
Raw/post originals remain distinct in `app-baselines.jsonl`. Exact replay:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_corpus.py --records D:\contextvoice-data\runs\s3-s-gate\app-baselines.jsonl --raw-arm app-original --proposal-arm app-postprocessed --output D:\contextvoice-data\runs\s3-s-gate\real-app
```

Actual **OpenRouter ASR alternative → gate** replay is also measured on a
partial frozen snapshot of U's running dev sweep: 16 source clips, nine with
prior context (five English/four Dutch), four ASR arms, 36 derived records.
There were 31 saved successful proposal pairs and five failed/not-yet-published
proposals retained as failures. Snapshot:
`D:\contextvoice-data\runs\s3-s-gate\u-records-snapshot.jsonl`.
Outputs: `real-u-dev\records.jsonl` under the same S output root. The four arms
are AssemblyAI universal-3-5-pro, Deepgram nova-3, ElevenLabs scribe-v2 and
scribe-v2-medical; their saved cloud transport was OpenRouter, not direct APIs.
These are ASR alternatives, not new Sol generative calls.

`scripts/proposal_gate_silver.py` derives independent references from context-free
source records only: app/derived/hinted rows never vote, one vote per independent
family, within-family conflicts abstain, scored/upstream families excluded,
at least two families and a strict majority must agree after word normalization.
Target spelling additionally requires two independent literal votes. Per-arm
coverage differs and is reported; there is no shared-cohort accuracy comparison.

The partial snapshot supplies **five** scorable path outputs: three successful
English outputs with 0/100 word errors, and two missing medical-arm outputs with
72/72 errors under retained failure denominators. This is sparse, different
per-arm silver coverage, not evidence for a default. **Zero independently agreed
context targets** were available, so TermAcc is unmeasured. Dutch silver coverage
is zero; no Dutch term-miss claim. User-gold/genuine wrong changes are unmeasured.

To replay a later saved sweep and rescore without any new cloud call:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_corpus.py --records D:\contextvoice-data\runs\s3-u-eval\records.jsonl --observed-only --output D:\contextvoice-data\runs\s3-s-gate\real-u
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_silver.py --source-records D:\contextvoice-data\runs\s3-u-eval\records.jsonl --gate-records D:\contextvoice-data\runs\s3-s-gate\real-u\records.jsonl --output D:\contextvoice-data\runs\s3-s-gate\real-u\silver
```

For an in-flight append-only sweep, take a private D: snapshot of complete JSONL
records first. `--observed-only` limits the manifest to saved raw-arm item ids;
failed/missing proposals within those ids remain included. One CPU clip executes
at a time. No audio encoding/upload/HTTP timing is inferred from saved outputs.
Include derived records with U's originals for its own independent scoring. Gold
rescore can consume the saved derived records after the review pack is filled;
U owns that command and silver-to-gold agreement reporting. No sent-message
reference or review-diff learning is performed here.

No dependencies added; uses the existing phonemizer/eSpeak stack. Shared files
and `generative.py` are unchanged. Product owns pipeline integration.
