# Sprint 3: explicit-review correction memory

Worker X, branch `w/s3-x-memory`, cloud budget/spend **$0**. CPU/stdlib only.
No recordings, installed-app data, T3 messages, or private transcripts were read
for this implementation. Tests use synthetic review fixtures. No personal memory
has been populated from user data and no user-gold accuracy is measured.

## Contract for T, S and product

```python
from contextvoice.context.personal_memory import PersonalMemory, ReviewAction

memory = PersonalMemory()  # D:/contextvoice-data/personal-memory/corrections.sqlite3
scope = {"project": "demo"}  # optional exact selectors: project, repo, thread
matches = memory.lookup("you state", context=scope)
terms = memory.terms(context=scope, limit=64)  # list[contextvoice.types.Term]
```

`lookup` returns `MemoryMatch(heard, intended, accepts, rejects, last_reviewed_at)`.
T may merge `terms` into its lexicon/spoken forms. S may consult accepted counts
as supporting evidence. Product may offer a suggestion. These APIs do not rewrite
text, bypass gates, or promise that a previously correct term is correct now.
`include_suppressed=True` exposes rejected matches to a verifier; ordinary lookup
and terms withhold any heard/term pair with an active applicable rejection.

Selectors on evidence must all match the query. Missing/mismatched project, repo
or thread never matches scoped evidence. Empty evidence scope means personal
global evidence. Callers should supply stable project/repo selectors where known.
R pack clips may carry `metadata.memory_context` with these selectors; otherwise
the current R v1 format contributes global evidence. No context is inferred from
current/future sent text.

Panel ingestion, only after a deliberate user action:

```python
memory.ingest([ReviewAction(
    event_id="stable-ui-event-id", review_id="stable-clip-and-span-id",
    source="review_panel", action="accept",  # accept | reject | clear
    heard="you state", intended="useState",
    reviewed_at="2026-10-14T18:00:00+02:00", context=scope,
)])
```

`review_id` identifies one reviewed span across revisions. Different clips use
different IDs; repeated clicks do not create independent evidence. `clear`
revokes that review slot. Independent accept/reject counts are per active review
slot, not per click. One active reject suppresses even several accepts. Clearing
or revising that rejecting slot removes its veto. Case/whitespace normalization
applies to heard lookup, while intended spelling is preserved exactly.
Clears require the original `review_id`; omitting it fails rather than silently
leaving the old acceptance active. Database connections close after each operation.

The source whitelist is `review_panel|review_pack`; other sources fail closed.
This is a trusted local ingestion API: callers must only construct ReviewAction
from real review actions, never relabel unchecked text as a review. No T3 sent/edit
diff, app transcript, baseline, silver consensus, or inferred acceptance is truth.

## R review pack and U gold rescore hook

```python
from contextvoice.data.correction_memory import ingest_review_pack
result = ingest_review_pack(memory, pack_payload, reviews_payload)
```

Accepts R's `schema_version:1` `pack.json` and `reviews.json` dictionaries:

- Pack: `pack_id`, `created_at`, `clips` with `id`, `original_text`,
  `variants:[{id,text}]`, optional `metadata.memory_context`.
- Reviews: matching `pack_id`, `revision`, `updated_at`, `reviews` keyed by clip ID
  with `actual_said`, `completed`, `decisions:{variant_id:accept|reject|clear}`;
  `events:[{event_id,clip_id,action,variant_id?,at}]` preserves review times.
- Only completed nonempty `actual_said` is gold. Draft text, notes, blank answers
  and completion flags without text contribute no positive evidence.
- Explicit whole-variant accept/reject yields bounded replacement spans compared
  with the original heard text. Completed user answers yield the same bounded
  heard-to-term pairs. Pure insertion/deletion and rewrites longer than eight
  tokens on either side are skipped. This is review-answer alignment, not sent
  message diff learning. Identical proposals from multiple engines count once per
  clip. A completed answer supersedes positive variant decisions for that clip;
  explicit rejects remain conservative vetoes.
- Ingestion is transactional and repeat-idempotent. New revisions reconcile
  clears, removed decisions and answers returned to draft. Older/conflicting
  snapshots and unknown clips/variants fail before changing memory. Historical
  evidence is retained privately. Re-running gold rescore does not add votes.

U's one-command saved-output gold rescore should call the hook above before
scoring, using its `--memory-path` as `PersonalMemory(path)`. Every saved engine
output is then scored against completed user answers; a memory-ingestion count
is not an accuracy metric. The agreed U command is:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/eval_user_bakeoff_gold.py --pack D:/contextvoice-data/user-review/pack.json --reviews D:/contextvoice-data/user-review/reviews.json --records <saved-output.jsonl> --output D:/contextvoice-data/runs/s3-u-eval/gold
```

U owns that rescore script. X supplies and tests the ingestion API. Standalone
ingestion from this worktree is:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/memory_ingest.py
```

Input defaults are `D:/contextvoice-data/user-review/{pack,reviews}.json`.
`--memory`, `--pack`, `--reviews` override paths. Output/error messages contain
only aggregate counts or generic failure status. Private SQLite storage must
stay under `D:/contextvoice-data` on Windows. No private text belongs in git.

## Future evaluation and measured status

Gold is pending user review. TermAcc, genuine wrong changes, learning benefit,
user-voice coverage, and end-to-end latency are **not measured**. Existing sprint
2 T3 sent-text comparisons are not training labels for this memory.
Lead steer 3 is applied: X remains explicit-review-only. This component does not
run ASR, force English, score language strata, merge Handy raw/post baselines, or
label engine outputs. Dutch/mixed heard forms and user-confirmed spelling are
preserved; synthetic coverage includes Unicode and mixed Dutch/code wording.

When labels exist, freeze an earlier-review snapshot, learn only those explicit
reviews, and score a later-review cohort using saved outputs/proposals. Keep
clips and duplicate utterances disjoint; freeze gate/ranking thresholds before
the later cohort. Report date boundary, number of eligible reviews, accepted and
rejected mappings, coverage, missed opportunities and gold errors. Compare the
same later clips with and without memory. Do not ingest later answers before
generating their evaluated outputs. U's post-hoc rescore may ingest all answers
for future product use, but that populated store cannot evaluate those same
answers as an independent learned benefit.

Queries accept `before=<timezone-aware ISO timestamp>` and include only evidence
reviewed **strictly before** it. Latest decision per review slot wins at that
cutoff. Missing per-action times use snapshot update time conservatively. An
initial export only reconstructs its active state, not every earlier draft;
freeze snapshots prospectively for the primary earlier/later experiment. Private
SQLite history supports replay of snapshots that have actually been ingested.

Validation: **26 passed** synthetic offline tests (final run, 17.87 seconds),
including concurrent idempotency, transactional failure, event ID collisions,
scope isolation, strict timestamp cutoff, rejection/clear/reaccept, pack draft
revocation, deduplication, gold supersession, and sanitized CLI errors.

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/personal_memory -q --basetemp D:/contextvoice-data/tmp/s3-x-memory-check
```

New dependencies: none. Shared-file changes: none. Integration required: T/S and
product call the published API; U calls ingestion from its gold rescore command.
