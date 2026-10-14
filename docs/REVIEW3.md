# Sprint 3 independent offline review

Worker: `s3-quality`, branch `w/s3-quality`. Budget/spend: $0. No provider calls,
GPU, installed-app inspection, shared-file changes, or new dependencies.

## Corrected evidence policy

- Real dictation app transcripts are unchecked baselines, not gold.
- T3 sent messages are unchecked and may supply strictly preceding context only.
- Silver means multi-engine agreement. Different settings of one engine are not
  independent source engines. Scoring a label-producing engine requires an
  independent leave-one-engine-out reference; unsupported items stay explicit.
- Gold requires explicit user review. Draft pack answers are not gold. The
  forty-clip pack and one-command saved-output gold rescore are owned by R-review
  and U-eval; this reviewer does not fabricate answers or duplicate rescoring.
- Private61 is distinct **synthetic voice from private messages**, a retrospective
  diagnostic. Historical sprint-2 false-alarm diagnoses do not establish genuine
  wrong counts on real recordings. Such counts remain unmeasured before user gold.
- Personal memory may ingest explicit accept/reject/clear review actions only;
  it may not learn from sent-message diffs, implicit edits, or silver agreement.
- Cloud ASR must use OpenRouter; direct-provider keys/adapters are outside scope.
- Language strata must separate English, Dutch/mixed, and undetermined flags.
  These flags are unchecked-text heuristics; Dutch must not be forced to English.
- Handy raw `transcription_text` and current-app `post_processed_text` remain
  separate unchecked baselines. Contextual S/T/W scoring uses genuine prior
  context only; ASR comparison retains no-context recordings.
- Review selection uses disagreement/term density independently of silver
  confidence, with about five easy controls. Gold rescoring must also report
  silver-to-gold agreement. Timed clips have at most three concurrent calls;
  batch wall timing includes encoding/upload/HTTP/return.

## Runnable checks

`scripts/sprint3_review_contracts.py` reads copied private artifacts only under
`D:\contextvoice-data`. It writes fixed finding codes and aggregate counts.
Neither stdout nor the report contains item IDs, private text, raw exception
strings, or provider errors. It does not invoke pipelines or models.

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\s3-quality\src'
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/sprint3_review -q --basetemp D:\contextvoice-data\tmp\s3-quality-review
& D:\contextvoice-data\venv\Scripts\python.exe scripts/sprint3_review_contracts.py --manifest D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl --output D:\contextvoice-data\runs\s3-quality\corpus-review.json
```

Optional switches: `--records <records.jsonl>`, `--frozen-ids <ids.json>` (a JSON
list of the expected selected IDs), `--pack <pack.json> --reviews <reviews.json>`,
and `--memory-events <events.jsonl>`. All paths must stay in the D: data root.
When checking scored rows, add `--source-records <records.jsonl>` to join actual
engine family and upstream dependencies instead of relying on arm names. Only
use `--frozen-ids` on a completed uniform cohort (for example a filtered test
arm), not an in-flight dev sweep or deliberately excluded reference cohort.
`--silver <silver.jsonl>` accepts U-eval's published family provenance overlay;
`--timing-evidence <evidence.json>` checks measured concurrency/boundaries.

The checker validates pending-reference isolation, label provenance, source
engine independence, strictly preceding timestamp evidence, UTC date holdout,
duplicate rows, corpus path containment, failure cohort retention, unsupported
genuine-wrong claims, latency boundaries, review completion, and review-only
memory provenance. Known missing metadata is a warning, not proof of leakage.
The exit code is 1 for a contradiction or read/write failure, 0 otherwise;
`status=evidence_missing` still needs follow-up before a positive claim.

For silver labels the provenance contract includes `source_engines`, optional
`engine_families`, `agreement_policy`, and per-scored-engine `excluded_engines`.
Gold includes source `review_pack` or `review_panel`, `explicit_user_review=true`,
and `reviewed_at`. Context timestamp evidence can use `latest_message_at`,
`latest_included_at`, `max_message_at`, or timestamped `messages`. Output timing
uses `latency_scope`; component timings must not claim `stop_to_editable`.
These are reviewer evidence fields, not changes to the shared production types.
Adapters will follow the committed worker schemas where names differ.

The optional timing evidence JSON contains `max_concurrent_clips`,
`cloud_asr_measured`, `wall_includes_encoding`, `wall_includes_upload`,
`wall_includes_http`, `wall_includes_return`, and optional timestamped `intervals`
(`started_at`, `finished_at`). Overlapping intervals are checked independently
against the limit of three, without exposing clip identity. If gold is populated,
include `completed_gold_items` and `silver_to_gold_agreement`.

`tests/sprint3_review/test_worker_regressions.py` exercises actual worker APIs
with synthetic fixtures, no HTTP or GPU. After merges it imports normally. For
read-only pre-integration checks set
`CONTEXTVOICE_REVIEW_WORKTREES=C:\Users\senni\contextvoice-wt`; PYTHONPATH still
points at this worker's src. Unintegrated APIs otherwise skip explicitly.

## Results and limits

- Offline contract and actual worker API regressions: **79 passed**, no skips,
  using the optional read-only sibling-source loader. Ruff and diff checks pass.
- Integrated review worktree full offline run: **2,992 passed, 3 skipped,
  54 subtests passed**, 410.88 s, `-m 'not gpu and not network'`. This run used
  authorized main merge `222464c` and collected the earlier 73 focused checks;
  the final six added checks passed in the subsequent 79-check focused run.
  Log: `D:\contextvoice-data\runs\s3-quality\offline-full-01.log`.
- Published real corpus metadata: **716 rows**, **683 Handy**, **33 Spokenly**;
  frozen date split **639 dev / 77 test**. All 716 references remain pending.
  The 676 Handy database rows are not the audio-corpus count; orphan/unreadable
  files are distinguished by the data worker's inventory.
- Independent metadata check found **0 contradictions / 0 missing evidence**:
  **590 English**, **62 Dutch**, **0 mixed**, **64 undetermined** heuristic flags;
  **396 context-bearing** items with strictly prior timestamp evidence,
  **320 no-context** items; all **683 Handy** rows retain raw/post separately.
  Context-thread associations remain timestamp-inferred and unverified.
  Prior context is available for **362 dev / 34 test** clips; all 396 context
  records report available edit-history checks.
- Initial local review pack: **40 clips / 5 provisional easy controls**. Answers
  are blank; `user_gold_pending` is expected. Selection code uses disagreement
  and term density without reading silver confidence.
- In-flight saved-output snapshot: **109 records / 7 arms**, **108 successful /
  1 failed**, no metadata contradiction. This is an unfinished sweep, not a
  complete cohort, frozen-test result, or accuracy measurement.
- Provisional dev silver overlay: **11 silver / 5 pending** labels out of 16,
  **0 provenance contradictions / 0 missing-evidence warnings**. This checks
  the global overlay metadata, not leave-family-out source-engine accuracy.
- Real-corpus accuracy, user-gold wrong changes, and Stop-to-editable latency:
  **not measured** by this worker. Language and control flags are not listened
  gold, and passing metadata checks cannot prove transcript truth.
- Proposal thresholds must be frozen before private/test replay, with tuning
  sources named. A retrospective gain cannot establish held-out tuning safety.
- Default promotion requires actual evidence and explicit safeguards. Product's
  published contract keeps defaults unchanged; gold safety is not established.
- Lead is requested to run the complete offline suite on merged main. A passing
  review worktree suite cannot substitute for post-integration validation.

## Owner follow-up

- U-eval's factory originally omitted cloud consent. Its current implementation
  propagates explicit consent and language autodetection; regression verified.
- Global gold discovery originally admitted W identifier lists as transcripts.
  U-eval now excludes `output_kind=agent_identifiers`; regression verified. W's
  intent rescore remains a separate metric and must be included in the final
  documented review workflow.
- Transport encoding/preparation/shared-call/total timing was initially dropped
  from saved metadata. U-eval's current whitelist retains those component fields.
- Product must consume language-safe acoustic follow-up `165dbe6` and pass known
  language to its callback. English-only acoustic scoring abstains on Dutch,
  mixed, and undetermined audio. No default promotion follows from abstentions.
- S's frozen private61 diagnostic retains 44/85 synthetic written targets versus
  55/85 ungated and two of twelve inherited diagnosed events. The recall target
  is not met, and survival of inherited events is not genuine-wrong measurement
  on real recordings. Threshold provenance and this limitation are documented.

Progress and subsequent aggregate findings:
`D:\contextvoice-data\sprint3-coordination\s3-quality.json`.
