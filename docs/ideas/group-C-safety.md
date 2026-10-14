# Group C safety: frozen primary audit

Worker `w/s3-gc-safety`; no paid calls, GPU, model imports, shared-file changes,
product defaults, or UI integration. Lead owns model continuation and freeze.

## Offline adapter

`scripts/group_c_safety.py` exports reference-free inference manifests separately
from evaluation references, validates structured outputs, renders three modes,
and re-scores immutable saved model/speed runs. All data/results are private D:
artifacts under `D:/contextvoice-data/sprint3-groups/C/safety/`.
`coordination/safety-contract.json` and `safety-progress.json` describe the handoff.

Two explicit schemas are supported. Models `{text,spans}` use final-text Unicode
offsets. The canonical final-schema parser validates each anchor; cumulative
length deltas remap the reconstructed heard backbone, including multiple edits.
Plain restores heard wording only in declared uncertain spans; it is not an
independent raw ASR. Speed `{heard_text,final_text,uncertain_spans}` anchors in heard
text; plain is that model-returned heard text. Corrected is final text. Annotated
retains the corresponding heard backbone and appends JSON-escaped alternatives.
Duplicate unanchored spans, overlapping anchors and producer-mode drift fail
validation. Alternative suggestions are not committed words: annotation metrics
score the heard backbone; agent-intent scoring belongs to W.

Missing, failed or invalid one-shot results score as empty output. Every failed
target/word denominator remains. Saved Whisper/app ASR is a separately named
offline baseline, never a zero-call fallback or a prompt input. Successful client
timing is separated from failure elapsed time; nested `timings_ms.stop_to_parsed`
is the producer's client scope, excluding composer delivery.

## Reference and context provenance

Public balanced DEV/TEST each have 55 hard clips and ten controls; hard targets
are 66/58. Fresh TEST has 219 hard clips/237 targets plus 20 controls/24 targets.
Publisher captions are independent of these scored models, not independently
listened gold. Hard cohorts were conditioned on local ASR misses and are not
population accuracy. FA counts exact case-sensitive supplied inventory terms;
unlisted false words can escape this inventory. Strict Unicode token differences
also expose case flips, but include benign punctuation/caption-format changes.

Lecture context end must be at/before crop start. AMI rows instead carry the frozen
producer policy: fixed task vocabulary plus verified previous same-meeting turns
ending at least 50 ms before crop start. Unknown provenance is rejected; source
policy acceptance is not an independent timestamp reconstruction.

Private corpus: 716 date-frozen clips, DEV639/TEST77; context-bearing DEV362/TEST34.
U's contextual subset is DEV9/TEST16. Context cutoff is recording timestamp minus
duration minus five seconds; every listed creation/known edit must precede it.
The known copied-T3 collector may emit fewer snippets than its eight provenance
messages under its 6,000-character cap; unknown mismatches are rejected. Thread
association and language/control flags are provisional, not verified app focus.

Silver is rebuilt from unhinted independent source-family votes, excluding Google,
OpenAI, or both for a derived hedge. App text and T3 sent messages never vote.
No user gold exists. Current source-only votes cover DEV; TEST references remain
absent until independent votes arrive. Unlabeled TEST clips retain attempt counts
but have no accuracy claims. Do not score agreement with a label-generating family
as independent accuracy.

## Strict controls and uncertainty

`group_c_safety_canonical_controls.py` is an exact git-show export of the canonical
scorer. The current bank has **632 textual rows**, 68 Dutch-mixed, 302 trap spans,
311 correct-term entries. Identity validation preserves 632/632 rows with zero
changes. Adversarial mutation is detected at 302/302 traps, including 254 case-only
flips; `rust` → `Rust` counts as wrong. These are scorer tests, not audio trials.
No synthetic audio is invented and no text-control model calls are claimed.

Uncertainty measures are strict reference-disagreement proxies: flagged-token/
span precision, disagreement coverage, and candidate support where exact token
block alignment permits scoring. Missing heard words have no token to mark and
are counted separately. These are not human uncertainty labels. Confidence is
uncalibrated self-report. Final-schema confidence concerns the chosen final span,
which need not be the first candidate. Brier/ECE require external span truth
matching that event and anchor; current calibration is **not measured**.

A separate **caption alignment proxy** computes n/Brier/ECE only for declared
chosen spans at canonical final offsets. All strict Unicode tokens must align
equal and contiguously to the corresponding publisher-reference tokens under
SequenceMatcher. An elsewhere substring cannot substitute for this alignment.
The same diagnostic against family-excluded silver is reported separately.
Neither field is formal external-span, acoustic, or user-gold calibration; those
remain n=0. Final-token disagreement coverage includes unflagged errors and
reference-only missing tokens, so confidence/annotation suppression cannot hide
omitted words from the coverage denominator.

## Frozen full primary TEST

Lead selected GPT audio mini, 16 ranked terms, temperature0, unique literal span
anchors locally converted to final offsets, max_tokens1024, timeout35s. Exact
candidate deduplication preserves case and option sets. Freeze preceded all full
TEST calls; audit verifies parameter and inference-source hashes against it.
All **320 planned clips** complete: fresh239, balanced65, private16. Public
producer scores reproduce with **zero mismatches**. Seven failed fresh hard JSON
outputs remain empty and retain every target/reference-word denominator.

| Cohort | Valid/attempts | Hits | Strict inventory FA | Word errors | Successful client p50/p95 s |
|---|---:|---:|---:|---:|---:|
| Fresh hard |212/219|165/237|18|633/4904 (12.91%)|1.993/3.147|
| Fresh controls |20/20|24/24|1|16/437|1.737/2.542|
| Balanced hard |55/55|43/58|1|178/1121 (15.88%)|1.724/2.658|
| Balanced controls |10/10|10/10|0|5/184|1.806/2.216|
| Private contextual TEST |16/16|unmeasured|unmeasured|unmeasured|1.990/3.150|

Strict case-only reference differences: fresh hard38/controls0; balanced hard9/
controls2. These include benign caption-format differences and are not human-gold
wrong-change counts. The controls still acquire ordinary word errors and one
inventory false insertion. Inventory FA is case-sensitive and incomplete outside
the supplied terms. Private TEST has **0/16 independent silver references**, not
zero errors: source-family votes cover DEV only, and no eligible TEST overlay or
user gold exists. All private attempts retain validity/timing counts.

**No primary default promotion.** Historical opt-in Sol gets225/237 fresh, FA4,
WER192/4904; Mini loses60 targets and adds14 inventory FA. Balanced Sol gets46/58,
FA0, WER136/1121; Mini loses3 targets and adds one FA. Mini is faster than the
historical Sol text stage, but these are not newly paired product timings and
Mini's medians exceed1.5s. Composer delivery and user intent remain unmeasured.

Caption-alignment proxy, chosen uncertain final spans only:

| Cohort | Compatible/n | Mean self-confidence | Brier proxy | ECE proxy | Covered/all strict final error units |
|---|---:|---:|---:|---:|---:|
| Fresh hard |137/373|.985|.6092|.6175|516/963|
| Fresh controls |19/32|.983|.3921|.3891|17/32|
| Balanced hard |19/87|.984|.7528|.7659|188/277|
| Balanced controls |8/13|.998|.3816|.3823|8/16|

Confidence is far above compatibility with this narrow strict caption event.
Captions are not listened gold; punctuation, written-form alternatives and
repeated-word alignment affect it. Spans are correlated within clips and selected
by the model, so this is neither all-word nor acoustic/user-gold calibration.
Formal external/gold reliability remains **n=0, Brier/ECE unmeasured**. Coverage
includes unflagged disagreements and missing reference tokens; valid-only strata
are available separately from failures. Do not suppress annotation by treating
these self-reports as calibrated probabilities.

Candidate-assisted oracle coverage adds **zero targets**: fresh165/237,
balanced43/58; controls retain24/24 and10/10. Valid alternatives suggest18 false
inventory terms on fresh hard, one on balanced hard, one on fresh controls, zero
on balanced controls; none add a false suggestion beyond already committed text.
Suggestions are not committed insertions; oracle containment is not TermAcc or
agent-intent accuracy. Invalid raw candidates receive zero credit.

Full handoff: `coordination/safety-final-models.json`; per-run private/public
audits: `safety/audits/models/final-*/summary.json`. The separate frozen speed
context experiment is pending; its small subset cannot establish global default
promotion over the complete primary failure.

## DEV selection and immutable replay provenance

The recovered eight-clip balanced pilots each contain six hard clips/seven targets
and two controls. Lite: 4/7 hard hits, FA0, WER12/108, successful client p50 16.95s.
Flash: 2/7, FA0, WER14/108, p50 2.80s. GPT audio mini: 4/7, FA0, WER16/108,
p50 1.72s. All three produce 8/8 valid outputs. Pro's six attempts time out and
score full deletions; they are not successful safety preservation. Earlier
memory/preparation-failed pilots and cancelled speed attempts remain separate.
Producer public metrics reproduce with zero mismatches. No default recommendation
can follow from these small DEV pilots alone.

Private DEV original calls (nine each) initially validate messages4/9 and terms6/9.
The lead traced failures to exact repeated candidate strings and made an OFFLINE
dedup replay without changing text, heard wording, anchors or option sets. Both
replays validate9/9. On the same seven OpenAI-excluded silver labels/304 words,
terms-only has16 errors (5.26%) versus messages20 (6.58%); both inventoryFA0 and
five strict case-only reference differences. Two clips lack silver, and there
are zero independently supported target terms. DEV preference: terms-only.
Replays have no fresh client timing; original calls/failures/producer hashes remain
immutable. The active pointer is `coordination/safety-private-dev-current.json`,
which links `safety-private-dev-comparison-dedup-replay.json`/`.md`; the legacy
original-invalid-arm comparison is preserved and is not the freeze rationale.

The producer's generic `digest()` LF-normalizes even binary audio bytes. The audit
verifies the raw current source hash and the producer's legacy normalized digest,
records the distinction, and never rewrites paid artifacts as raw-hash evidence.

## Commands and verification

From this worktree, set `PYTHONPATH="$PWD/src"` and use the shared Python:

```powershell
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/group_c_safety.py prepare
& $python scripts/group_c_safety.py audit-models
& $python scripts/group_c_safety.py audit-speed
& $python scripts/group_c_safety.py audit-speed-recovery
& $python scripts/group_c_safety.py compare-private-dev --replay
& $python scripts/group_c_safety.py controls
& $python -m pytest tests/group_c_safety/test_safety.py -q --basetemp D:/contextvoice-data/sprint3-groups/C/safety/pytest-final
```

Run one Python process at a time and wait for exit. Focused verification: **42
tests pass**, scoped Ruff passes. New dependencies: none. Shared-file requests:
none. Private TEST accuracy awaits independent references or explicit user gold;
scoring never changes a freeze or retries a paid request.
