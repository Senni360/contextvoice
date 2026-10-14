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

## Results and limits

- Synthetic contract regression: 47 passed offline (initial run).
- Real-corpus quality, user-gold wrong changes, and Stop-to-editable latency:
  **not measured** by this worker; corpus publication is pending at first commit.
- Proposal thresholds must be frozen before private/test replay, with tuning
  sources named. A retrospective gain cannot establish held-out tuning safety.
- Default promotion requires actual evidence and explicit safeguards. Product's
  published contract keeps defaults unchanged; gold safety is not established.
- Lead is requested to run the complete offline suite on merged main. A passing
  review worktree suite cannot substitute for post-integration validation.

Progress and subsequent aggregate findings:
`D:\contextvoice-data\sprint3-coordination\s3-quality.json`.
