# Local forty-clip user review

The review pack lives at `D:\contextvoice-data\user-review\index.html`.
Audio and transcripts are private local artifacts; the repository contains only
the builder, server, synthetic tests, and this guide. No cloud calls, GPU, or new
dependencies are needed. Budget: $0.

## Run

From the assigned worktree (or main after the lead integrates):

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_user_review.py serve
```

Open `http://127.0.0.1:8773/` in Helium or the T3 native preview. Keep the
terminal open; Ctrl+C stops this server. Opening index.html directly explains
that the local server is required. The server never touches installed apps.

Listen to a clip, compare saved outputs, and enter the words actually spoken
in the initially blank field. **Save reviewed answer** marks a nonempty answer
completed. **Save draft** stores it without gold status. Moving clips saves an
unsaved answer as a draft. Editing a completed answer requires another explicit
reviewed save to restore gold status. Notes are optional.

Accept/reject buttons create explicit review events for a particular saved
variant; **Clear choice** revokes that decision. These actions never fill the
answer field. The download link exports the same durable JSON stored at
`D:\contextvoice-data\user-review\reviews.json`. A successful save message
means an atomic local JSON replacement has completed, not browser-only storage.

## Build or refresh before reviewing

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_user_review.py build --manifest D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl --outputs D:\contextvoice-data\runs\s3-u-eval\records.jsonl
```

Repeat `--outputs <saved-jsonl>` for S/W/V outputs. Omitting it builds a provisional
pack using app baselines only. Rebuild after engine outputs arrive, **before**
the user reviews. A pack with review events is frozen; rebuilding is rejected.
To make a new pack use `--output-dir D:\contextvoice-data\user-review-new`.
Do not run a builder while the same pack's server is running. An OS file lock
rejects a second server or builder, even on a different port.

The default count is forty distinct playable recording paths. About five slots
are provisional easy controls; the remaining slots prioritize independent
engine/path disagreement, changes from the raw app transcript, and heuristic
identifier/technical-term density. Selection never consults silver confidence
or references. Neither easy controls nor technical words are human labels yet.
When available, four Dutch/mixed recordings retain minority-language coverage;
control slots prefer clips with saved engine outputs.
Language comes from the corpus heuristic, or a fallback functionword heuristic,
and is recorded as en/nl/mixed/unknown with its provenance. These flags are not
language gold. No transcription or English-forcing happens in this worker.

Handy raw `transcription_text` and `post_processed_text` stay separate reviewable
app-baseline variants. Neither contributes to engine disagreement votes. Failed
engine records are not shown as text alternatives, but remain in U's saved
records and future gold-scoring denominators. No current/future T3 sent text or
reference field is used by the builder.
Derived proposal-gate and incremental correction paths are shown alongside ASR
outputs with kind=correction_path. Path disagreement does not imply independent
engine-family evidence; U's silver policy controls that separately. Predicted
agent identifiers are excluded because they are not transcript alternatives.
Aggregate clips_with_asr_outputs distinguishes new ASR from correction replay.
The page shows three engine/path alternatives initially; additional saved outputs
are available in an expandable section, with both app baselines always visible.

## Contract for X and U

`pack.json` schema_version=1 contains pack_id, created_at, and clips. Each clip
has id (unchanged corpus ID), audio (relative media path), original_text (raw
app baseline), post_processed_text, variants (`id,label,text,source`, optional
kind=app_baseline), selection_reasons, and metadata. Metadata includes source,
split, label_kind=app_baseline_unreviewed, duration_s, language, language_source,
term_density_provisional, engine_output_count, control_candidate.
`metadata.memory_context` contains known project/repo/thread selectors from
explicit corpus scope fields only. It is `{}` when unknown, with
memory_scope=global: absent scope becomes explicit global review evidence.

`reviews.json` schema_version=1 contains pack_id, revision, updated_at, reviews
(map keyed by clip ID), and events. A review contains actual_said, completed,
completed_at (UTC ISO string or null), updated_at, notes, and decisions (map
variant ID to accept/reject). An untouched clip has no review entry; treat its
answer as blank and completion as false. **Only completed=true with nonempty
actual_said is an answer reference for U's gold rescore.**

Events have stable event_id, clip_id, at (UTC ISO), and action:

- actual_said/note: value is the explicitly entered string.
- complete: value is true or false. completed_at records the active completion.
- accept/reject/clear: variant_id, heard=raw app transcript, intended=variant text.

X must ingest active explicit choices and completed answers, applying clear and
draft revocation. Rejected text is not a substitute target. An accepted whole
variant does not automatically become a typed-answer reference in U's rescore.
Review timestamps allow future earlier-review/later-review splits.

API: GET `/api/pack` (pack plus per-server csrf_token), GET `/api/reviews`,
GET `/api/export`. POST `/api/reviews` accepts base_revision, clip_id, optional
actual_said/completed/notes, and optional variant_id plus decision=accept|reject|clear.
POST requires same-origin Origin, JSON content type, and X-Review-Token. Stale
revisions return 409 without overwriting disk. Copy an unsaved answer before
reloading after a conflict. Host validation rejects DNS rebinding; binding is
IPv4 loopback only. Audio is served from an exact selected-file allowlist with
byte-range seeking. No generic directory/static-file exposure or external assets.
Transcripts use textContent; HTML/script-looking transcript text is inert.

U-eval owns saved-output gold rescoring, including silver-to-gold agreement,
separate language strata, all saved arms/failures, and X memory ingestion:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/eval_user_bakeoff_gold.py --pack D:\contextvoice-data\user-review\pack.json --reviews D:\contextvoice-data\user-review\reviews.json --output D:\contextvoice-data\runs\s3-u-eval\gold
```

This command requires U's integration; review answers are future user gold.
It discovers saved worker outputs under D:\contextvoice-data\runs. U's optional
`--records <one or more saved-jsonl>` overrides discovery if an exact list is needed.
Score the frozen outputs first, then ingest the reviewed pack into X memory;
never learn test answers before evaluating those saved outputs.
Accuracy, genuine wrong changes, and silver-to-gold agreement are **not measured**
by this worker before the user supplies answers. Corpus/selection counts and
verification results are reported in the worker's aggregate coordination JSON.

## Verify

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/user_review -q --basetemp D:\contextvoice-data\tmp\s3-r-review-check
```

Synthetic tests cover selection/provenance, separate raw/post variants, language
flags, five control slots, durable edits and revocation, explicit choices,
revision races, reviewed-pack freeze, loopback/CSRF/Host checks, file allowlists,
audio seeking, and single-server ownership. Browser checks use synthetic text
and audio only; automated testing never creates user gold.

Delivered snapshot: forty real Handy clips, five provisional easy controls,
39 raw/post baseline pairs, 23 saved-output disagreement cases, and 35 changed
outputs. All forty have saved system paths; sixteen also have new ASR outputs.
Language strata are 25 English, seven Dutch, zero mixed, eight undetermined.
Twenty-nine have published prior-context availability; timestamp association
remains provisional. Dev/test counts are 37/3, with 535.26 seconds of audio.
Selection is a hard review cohort, not an unbiased accuracy sample.

Validation: 26 owned offline tests passed; Ruff passed. Synthetic native-preview
checks verified blank-answer validation, draft-versus-gold behavior, explicit
accept/reject, completion timestamps, durable reloads, expanded alternatives,
no console errors, and no phone-width horizontal overflow. Real loopback checks
verified all forty audio range routes without writing any review. The real
reviews file has revision zero, zero events, zero gold answers. No cloud calls
or GPU jobs were made. Counts may change when the lead refreshes saved outputs
before review; the coordination JSON records the latest aggregate snapshot.
