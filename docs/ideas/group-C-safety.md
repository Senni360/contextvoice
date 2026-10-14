# Group C safety and provenance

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

## DEV snapshot, 20:20 CEST (selection only)

The recovered eight-clip balanced pilots each contain six hard clips/seven targets
and two controls. Lite: 4/7 hard hits, FA0, WER12/108, successful client p50 16.95s.
Flash: 2/7, FA0, WER14/108, p50 2.80s. GPT audio mini: 4/7, FA0, WER16/108,
p50 1.72s. All three produce 8/8 valid outputs. Pro's six attempts time out and
score full deletions; they are not successful safety preservation. Earlier
memory/preparation-failed pilots and cancelled speed attempts remain separate.
Producer public metrics reproduce with zero mismatches. No default recommendation
can follow from these small DEV pilots; the frozen full evaluation is pending.

Private DEV original calls (nine each) initially validate messages4/9 and terms6/9.
The lead traced failures to exact repeated candidate strings and made an OFFLINE
dedup replay without changing text, heard wording, anchors or option sets. Both
replays validate9/9. On the same seven OpenAI-excluded silver labels/304 words,
terms-only has16 errors (5.26%) versus messages20 (6.58%); both inventoryFA0 and
five strict case-only reference differences. Two clips lack silver, and there
are zero independently supported target terms. DEV preference: terms-only.
Replays have no fresh client timing; original calls/failures/producer hashes remain
immutable. Detailed aggregates are in coordination's `*-dedup-replay.json`/`.md`.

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
& $python scripts/group_c_safety.py compare-private-dev --replay
& $python scripts/group_c_safety.py controls
& $python -m pytest tests/group_c_safety/test_safety.py -q --basetemp D:/contextvoice-data/sprint3-groups/C/safety/pytest-final
```

Run one Python process at a time and wait for exit. Focused verification: **36
tests pass**, scoped Ruff passes. New dependencies: none. Shared-file requests:
none. Full-model and private TEST conclusions will replace this DEV snapshot when
saved runs and independent references land; scoring does not change a freeze.
