# Sprint 3 real user dictation corpus

Worker `s3-r-data`, branch `w/s3-r-data`. Budget $0; no cloud, GPU or LLM calls.

First immutable corpus published on 2026-10-14 at about 18:35 CEST:
`D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl`.
All private audio, transcripts, contexts, copied databases and generated outputs
remain under D:. This document contains aggregate measurements only.

## Commands

Run in the assigned worktree:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
$python='D:\contextvoice-data\venv\Scripts\python.exe'
& $python scripts/data_user_dictation_build.py build
& $python scripts/data_user_dictation_build.py validate --verify-audio
& $python -m pytest tests/user_dictation -q --basetemp D:\contextvoice-data\tmp\s3-r-data-tests
```

`build` uses existing copies in `D:\contextvoice-data\user-dictation` and refuses
to change a published manifest. It does not recopy installed dictation apps.
`inventory` saves copied DB schemas privately and prints a fixed status only.
All CLI errors print their exception type only, never exception messages or SQL.

`snapshot-t3` copies database bytes and WAL to D: before parsing any content.
It never opens an installed database through SQLite, copies its SHM, modifies
app files, or stops an installed app. Copies must have unchanged source metadata
through the copy and pass private-copy SQLite `quick_check` before publication.
Live v2 copying failed after three changing-source attempts. A stable legacy
`state.sqlite` byte-copy passed on the first attempt. The historical helper's
output name remains `t3/statev2.snapshot.sqlite`; its actual source is **legacy**
`state.sqlite`, recorded in `snapshot-provenance.json`. It contains 3,193 messages.

## Manifest contract (schema v1)

One JSON object per clip. `audio` is relative to the corpus root; all published
WAVs are 16 kHz mono PCM16. `audio_sha256` permits content validation.

- `id`, `source` (`handy` or `spokenly`), `source_id`, `speaker=user`.
- `original_text = transcription_text`: unchecked raw app ASR baseline.
- `app_output_text = post_processed_text`: unchecked app rewrite baseline.
  For Spokenly this is `ai_result_text`. Missing baselines remain empty.
  Neither baseline is a reference. Secrets are removed by the existing T3
  sanitizer before serialization; private transcription text is never printed.
- `text`, `reference_text`, `spoken`, `target_terms`: empty in the source corpus.
- `label_tier = label_kind = pending_silver`; `reference_provenance` explicitly
  denies app-baseline and T3-sent labels. U-eval writes independent silver
  overlays separately, with engine-family exclusions. Future explicit user
  review is gold. No actual accuracy or genuine wrong counts measured here.
- `recorded_at`, `date`: UTC, from copied app timestamps (seconds for Handy,
  milliseconds for Spokenly). Their start/completion semantics are unverified;
  `timestamp_provenance` records that limitation. Orphan Handy timestamps come
  from copied filenames and lack a transcript baseline.
- `duration_s`, `sample_rate`, `channels`, `split`.
- `language`: `en`, `nl`, `mixed`, or `undetermined`. `language_heuristic` records
  raw-baseline function-word counts, `human_verified=false`, and
  `asr_language_hint=null`. This heuristic is not listened language truth.
  Use ASR autodetection and separate language strata; do not force English on
  Dutch/mixed clips or report such language errors as technical-term misses.
- `control_candidate`: real recording with no recognized technical markers in
  the raw baseline, at least four words. These are provisional candidates for
  negative controls, pending user review, not confirmed technical-term absence.

`contexts/<context_id>.json` is directly compatible with `ContextBundle`:
`summary`, `snippets`, `terms` (serialized `Term` objects). No source transcript,
current sent message, future messages, title, current repo or future file state
is used to construct context.

`context_provenance` records cutoff, inferred thread, prior message IDs/times,
message count, and `association_verified=false`. Cutoff is recording timestamp
minus the entire audio duration minus five seconds, conservative under both
start/completion timestamp interpretations. Association uses only the latest
**prior** user-message timestamp within 30 minutes. Selected messages have
`created_at < cutoff`; any known edit at/after cutoff is excluded. At most eight
messages, 6,000 characters and 64 terms are supplied. Thread focus is unverified;
timestamps do not prove the utterance was sent to that thread. No preceding
match means an empty context, with no fallback to future history.

U should evaluate all recordings, including empty-context clips. Contextual
S/T/W evaluations should select nonempty prior-context clips and disclose the
inferred association limitation. Context coverage is an observed timestamp
join count, not proof of app focus or intent correctness.

## Measured inventory and frozen date split

Audio duration comes from libsndfile headers, not app duration estimates.
Rows/joins come from copied SQLite/JSON metadata; no source audio was listened
to or transcribed by this worker.

| Quantity | Measured |
|---|---:|
| Copied Handy WAVs | 685 |
| Handy DB rows / matching audio | 676 / 676 |
| Handy audio without a DB row | 9 |
| Copied Spokenly JSON/WAV pairs | 33 |
| Unreadable Handy WAVs excluded | 2 |
| Published Handy / Spokenly clips | 683 / 33 |
| Published total / audio hours | 716 / 5.527856 |
| Nonempty raw / processed baselines | 702 / 694 |
| Prior-context clips / no-context clips | 396 / 320 |
| Handy / Spokenly prior-context clips | 396 / 0 |
| Provisional no-marker control candidates | 396 |
| English / Dutch / mixed / undetermined | 590 / 62 / 0 / 64 |
| Silver / gold labels supplied | 0 / 0 |

Wispr's copied `History` has zero rows, including no audio-bearing history
entries; `Polish` has 17 text rewrite rows. Those are not audio clips and not
labels, and are excluded. No recoverable Wispr audio was measured.

Dates are split before label generation: latest 20% of the 40 distinct UTC
recording dates (eight dates) are test. `split-freeze.json` stores all IDs and
date assignments and rejects incompatible rebuilds. Labels are never used in
split selection. A date appears in only one split.

| Split | Dates | Clips | Hours | With context | Provisional controls | Language en/nl/undetermined |
|---|---|---:|---:|---:|---:|---|
| Dev | Aug 19–Sep 24 | 639 | 4.881372 | 362 | 363 | 532/59/48 |
| Test | Sep 26–Oct 14 | 77 | 0.646483 | 34 | 33 | 58/3/16 |

Every Spokenly recording is in the later date-held-out test. That also changes
app composition between dev/test; it is not an app-balanced random split.
The legacy T3 snapshot supplies no context for Spokenly Oct 11–14. Aggregate
per-date/per-source context and language counts are saved in `inventory.json`.
Durations: 289 clips <=10s, 215 additional <=30s, 118 additional <=60s, 94 >60s.

## Handoff

Coordination: `D:\contextvoice-data\sprint3-coordination\s3-r-data.json`.
The source manifest is immutable; U-eval/review/memory workers should write
their own overlays/results, keeping source IDs. U-eval owns saved-output gold
rescoring and silver-to-gold agreement; R-review owns the ~40-clip review page
and X owns explicit-review-only memory. No sent-message labels or learning.

No new dependencies or shared-file changes are needed. `soundfile` and pytest
already exist in the shared environment. Ten offline synthetic-fixture tests
pass, including copy-before-inspection, source preservation, strict prior/current/
future/edit exclusion, date freeze conflicts, empty reference enforcement and
language strata. The actual 716-clip corpus passed `validate --verify-audio`.
Remaining limitations: heuristic
language/control flags, inferred focus, unknown start/end timestamp semantics,
two unreadable clips, empty baselines for some retained audio, and gold pending.
