# T3 conversation context

`contextvoice.context.t3` collects recent user/assistant messages, the effective
project/worktree path, actual changed/checkpoint files and exact salient terms.
It runs locally without LLM calls, GPU work, network requests or repository scans.

```python
from contextvoice.context.t3 import T3ContextProvider, collect_t3_context

# Retain this instance in a background context-preparation service.
with T3ContextProvider(thread_id=None) as provider:
    snapshot = provider.snapshot()
    bundle = snapshot.context
    # Safe status output: counts/selection/revision/timings, not message bodies.
    print(snapshot.selection, snapshot.revision, snapshot.timings)

# Pin the composer thread when its ID is known; no silent fallback on a miss.
bundle = collect_t3_context(thread_id="your-thread-id")
```

`root` accepts the T3 home (default `~/.t3`), its `userdata` directory or a direct
SQLite filename. `statev2.sqlite` is preferred; legacy `state.sqlite` is used when
v2 is absent (or when explicitly supplied as `root`). A busy/current v2 store or a
missing/deleted v2 ID never falls through into older legacy state.
Import directly from `contextvoice.context.t3`; no package-level export is required.

## Selection and app integration

`T3ThreadSnapshot` exposes `thread_id`, `project_path`, `worktree_path`,
`workspace_root`, `title`, `updated_at`, `messages`, `touched_files`, `context`,
`selection`, `is_active`, `warnings`, `revision`, `cache_hit`, `cache_status` and
`timings`. `messages` is a chronological list of frozen `T3Message` objects with
`.role`, `.text`, `.created_at`, `.message_id`. `project_path` uses the worktree
when present; otherwise it uses the project's workspace root.

- `explicit_thread`: caller-supplied ID, including a child thread if explicitly
  requested. Missing/deleted IDs yield `unavailable`, never another conversation.
- `inferred_recent`: excludes deleted/archived/delegated/child threads, prefers
  unsettled top-level threads, ranks recent user messages/recorded visits and uses
  update time only when user/visit activity is absent. If all eligible threads are
  settled, it follows the most recent one.
- `unavailable`: empty context with short warning codes for missing, busy, corrupt,
  unsupported or resource-exhausted local state. Failed refreshes never silently
  serve a previously cached conversation.

**Neither default selection nor an explicit ID proves UI focus.** `is_active` is
`None`; inferred selection carries `ui_active_thread_unknown`. The observed client
settings do not persist a selected composer ID. Documented MCP `t3_thread_list`
reports the *calling* thread and `t3_thread_read` reads an explicit thread's state;
these are not evidence of the user's active composer. UI/MCP app integrations
should supply the exact selected ID when they can observe it.

`revision` (also `.version`) hashes bounded sanitized content, paths, selection
and terms. It stays stable across unchanged polls. In default read-only mode,
`cache_status='readonly'`, `cache_hit=False` and `copy_ms=0`: each call reads current
committed state rather than a collector content cache. In explicit copy mode,
`cache_hit` means the unchanged **base database copy** was reused; the WAL and
context are still refreshed. Copy statuses are `database_copy` and `wal_refresh`;
failed snapshots use `unavailable`. `timings` contains measured `copy_ms`, `read_ms`,
`total_ms`. Retain one provider in the background worker and prepare snapshots
before recording/release. The app owns its cache age policy and in-memory hotkey
route. Call `close()` on shutdown to drain reads and remove any private copies.

## Bounded background preparation and shutdown

`T3ContextProvider(..., snapshot_timeout=2.0)` applies one global time budget
in seconds to each `snapshot()` call, including lock wait, copying, every retry,
queries, extraction and revision generation. The value must be finite and
positive; booleans are rejected. `None` explicitly allows unlimited preparation.
The default is two seconds for direct reads. To retain the former copy budget,
use `source_mode="copy", snapshot_timeout=25.0`. The budget governs background
preparation; it does not establish dictation latency.

`snapshot(*, cancel_event: threading.Event | None = None)` accepts a caller-owned
event. Setting it cancels queued or running preparation; a pre-set event stops
before source work. Use a fresh event (or clear it after the old call has drained)
for a later preparation on the same open provider.

`close()` signals permanent provider cancellation **before acquiring its lock**,
drains active preparation and deletes private copies. It is idempotent. Calls
after close return `snapshot_cancelled`; construct a new provider to restart.
Context-manager exit calls `close()`.

Timeout and cancellation return empty, `unavailable` snapshots with exactly
`warnings=['snapshot_timeout']` or `warnings=['snapshot_cancelled']`, empty
revision, `cache_hit=False`, and `cache_status='unavailable'`. No error text,
message payload or previously collected context is returned. Existing measured
copy/read/total timings remain available. The application owns any stale-context
age policy and should keep one background refresher rather than prepare snapshots
on recording/release.

Cancellation/deadline checks run before and after every at-most-1 MiB copy chunk,
between stages/retries, during bounded extraction, and through a SQLite progress
handler every 1,000 virtual-machine instructions. Lock waits check at most every
50 ms. These checks are cooperative: one blocking OS filesystem call or native
SQLite JSON operation cannot be forcibly interrupted and drains at the next
check. Direct reads use normal SQLite read locks. Copy mode adds no source
SQLite locks. A stopped recopy invalidates base-copy reuse so a partial copy
cannot be treated as a validated snapshot.

## Read-only capture and limits

Default `source_mode="readonly"` opens the **live** SQLite filename using a
`file:...?mode=ro` URI, `query_only=ON`, and `busy_timeout_ms=25`. The busy timeout
accepts integers from 0 through 50 ms. **Never use `immutable=1` on a live store**:
normal WAL visibility and coordination must remain enabled. Each snapshot holds
one read transaction for coherent committed projections and closes its connection
on success, failure, cancellation or timeout. It creates no private DB/WAL copy.

An SQLite authorizer permits projection reads, metadata inspection and the read
transaction, and rejects DDL, updates/inserts/deletes, auth-table reads, ATTACH,
migrations, checkpointing, journal-mode changes and disabling query-only. No T3
app/state writes are performed. SQLite read-only WAL access still participates in
normal shared-memory/read-lock coordination; this is not a promise that the `-shm`
file is untouched. In [SQLite WAL mode](https://www.sqlite.org/wal.html), readers
do not block ordinary writer commits. Long readers can delay checkpoint progress
and WAL reclamation, so snapshots are short and connections always close. A test
holds a reader transaction and cursor open while a separate writer commits with
zero lock-wait timeout, using **only a temporary D: fixture**. A standalone
proof measured the writer commit at 179.056 ms while both reader objects remained
open; the current read retained two old messages and the next snapshot saw three.
The original T3 store is never written to prove concurrency. Rollback-journal mode has different locking;
lock conflicts return empty `snapshot_busy` after the short busy wait.

Read-only lookups run `EXPLAIN QUERY PLAN` before bounded thread/project queries
and require an indexed `SEARCH`; missing indexes fail empty rather than scan large
message/file projections. The inspected live schema provides thread-created
message, thread-ordinal item, thread checkpoint and primary-key project indexes.
Inferred selection still considers up to 256 eligible recent thread metadata rows;
it can cost more than an exact ID lookup and does not establish composer focus.
No index is created or altered. Plans and private payloads are not logged.

Explicit `source_mode="copy"` preserves the former strict no-source-SQLite path.
SQLite connects only to a private copy under
`CONTEXTVOICE_DATA/runs/s2-t3/snapshots` (default D:); source DB/WAL use ordinary
binary file reads, without a SQLite backup connection or source `-shm` copying.
`snapshot_dir` is used only in copy mode and must be outside T3 state. Base-file
metadata and WAL headers/salts are checked around copying; safe WAL appends are
accepted, while checkpoint/reset races allow up to three attempts within the
global budget before `snapshot_busy` or `snapshot_timeout`. A changed base DB
requires a full recopy. Copies contain sensitive state: keep them private and
close the provider. There is no automatic fallback from read-only into copying.

Defaults: 20 messages, 4,000 characters per message, 24,000 total message
characters, 64 touched files, 256 terms, eight 500-character context snippets.
Messages are read from projection message tables; tool output, reasoning,
attachments and arbitrary provider/auth payloads are excluded. Common credential
assignments, prefixed environment credentials, auth/cookie headers, private keys,
known token formats and URL credentials are redacted before extraction. Sensitive
file paths (including `.env`) are excluded. Arbitrary unlabeled secrets cannot be
identified reliably; do not log/serialize full snapshots. Message/context/title
bodies are excluded from default dataclass representations.

Only file-change/checkpoint metadata counts as `touched_files`; mention alone is
not a write. Files are not opened. Very long messages are clipped, candidate thread
metadata is bounded to 256 eligible recent rows. Thread queries select bounded
JSON metadata fields rather than fetching and decoding entire payloads in Python;
message text extraction remains bounded to 64K before sanitization. Schema changes
may make state unavailable. This provider alone does not establish dictation
accuracy or latency for the complete product.

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/context/test_t3.py -q `
  --basetemp D:\contextvoice-data\tmp\s2-t3-unique-run
```

## Measured live read-only fetches (2026-10-13)

Five consecutive explicit lead-thread calls returned 20 messages, seven file paths
and 256 terms, without warnings or private copies. Total times were 30.852, 32.818,
20.780, 26.464 and 25.794 ms; each `copy_ms` was zero. These are observed local
fetch timings, not a guarantee under contention or a measurement of the complete
hotkey/product path. Only counts, selection/status and timings were recorded in
`D:/contextvoice-data/runs/s2-t3/readonly-live-smoke.json`; no message bodies were
logged. The app's retained background sampler owns the cached hotkey route.

## Shared T3 term extraction

`collect_t3_messages(messages, *, title='', touched_files=(), project_path=None,
max_messages=20, max_message_chars=4000, max_total_message_chars=24000,
max_terms=256)` is exported from `contextvoice.context.t3`. It accepts chronological
`T3Message` objects or composer `role`/`text`/optional `message_id` mappings. The
SQLite provider uses this helper; composer sessions should use the same helper.
It performs no repository reads, DB access, downloads, network calls or GPU work.

Plain prose words are excluded from the substitution inventory entirely. This
fails closed without an incomplete downloaded dictionary. Eligible evidence is
simple backticked identifiers (`mode`), camelCase/PascalCase with internal case
transitions, snake_case, supported filenames, and a small explicit set of known
technologies/acronyms. Sentence-start capitalisation does not qualify a word.
Observed `Whisper`, `T3` and `EmbeddingGemma` are explicit technology exceptions.
Unambiguous T3/Embedding Gemma variants preserve their observed spelling; lowercase
`whisper` qualifies only in model/acoustic prose (audio, ASR, transcription, model,
speech or another central technology cue). A quiet ordinary whisper is excluded.
The collector never promotes `users` to `Users` or normalises entity case.

Paths are removed before code extraction; only actual supported filename
basenames survive. Directory names and OS account names cannot become terms.
Account names are derived dynamically from the OS environment, home/getpass and
project Users/home metadata, including code-styled occurrences. No account name
is hardcoded. Sensitive files remain excluded. Sanitized prose remains available
as bounded snippets even when it contributes no substitution candidates.

User evidence outweighs assistant evidence. Recurrence uses distinct message IDs
(or distinct role/text when IDs are absent), with logarithmic boosts; repeating a
term many times within one message contributes once. Titles add supporting terms
but do not count as user evidence or recurrence. Terms retain exact observed case.

## Local evaluation handoff

`scripts/context_t3_eval_s2.py freeze`, `synth`, and `replay --hypotheses <D:path>`
prepare and measure **real T3 messages + synthetic voices**. Private manifests,
limited sanitized prior messages, audio, contexts and raw hypotheses stay on D:;
none belong in repository artifacts. Freeze reads exact selected threads through
indexed original `mode=ro` SQLite with query-only and the 25 ms busy timeout.
Each context contains only that target's own strictly earlier messages (latest
20, usual bounds). Titles and touched files are omitted because their historical
availability cannot be established. Labels use observed target identifiers and
technology entities, without intersecting with either inventory; missing context
targets remain in the denominator. Selection and both contexts are hashed before
CPU-only Kokoro audio generation or ASR. Old/new TermFA uses the identical union
inventory plus common-word controls. Replay uses the same unhinted raw transcript
for both conservative no-phone fusion variants; actual hinted decodes are separate
measurements owned by the eval worker. These are synthetic voice results, not
real-human or live-coding acoustic accuracy.

Bare paths end at whitespace so multiple adjacent paths are filtered independently.
Paths containing spaces should be backticked; bare paths with spaces are ambiguous
and only their first whitespace-delimited segment is treated as path metadata.
A terminal `:line` or `:line:column` suffix is removed before filename extraction.
The parser does not recursively reparse path remnants.

## Term inventory measurements (2026-10-13 follow-up)

The immutable v4 evaluation uses 26 distinct native user messages from the two
confirmed top-level user threads, 11 target labels and 20 actual target-free
controls. A fixed pre-ASR rule chooses the earliest contiguous excerpt of up to
50 words maximizing distinct annotated identifiers/entities. Missing-context
labels stay in the denominator. All selection/context/audio artifacts are local
under `D:/contextvoice-data/runs/s2-t3/real-messages-synthetic-voices-v4`; READY was
published at 17:49:25 Amsterdam. Three existing CPU Kokoro voices synthesize the
actual sanitized excerpts; these are **real T3 messages + synthetic voices**.

Across the 26 strictly prior-message contexts, old/new candidate counts are
6,559/827 total (252.27/31.81 mean). Coverage is 4/11 versus 5/11. Entries matching
the fixed junk/common-word control set fall from 85 to zero. These inventory
counts measure substitution exposure, not acoustic false alarms. One cold serial
preparation pass measured mean extraction times of 12.24/28.39 ms and maxima
22.55/57.61 ms; it is not a controlled end-to-end latency benchmark.

A separate current inferred-thread snapshot (20 messages, nine files) yielded
256/31 old/new terms and nine/zero tracked junk entries. Observed `T3` rank rose
28 to 1 (weights 5.20 to 4.29), `Whisper` rank 30 to 2 (4.03 to 3.66), and
`EmbeddingGemma` remained near the top at rank 3 to 4 (12.03 to 3.50). Lower total
weights reflect distinct-message evidence rather than raw repeated occurrences.
This snapshot is a live inventory check and is separate from frozen evaluation.
Five current read-only inferred fetches measured 31.774, 25.862, 27.356, 28.227
and 26.160 ms, all with zero copy time. These observed post-filter fetch timings
are separate from ASR/fusion latency and are not a controlled before/after speedup.

## Matched acoustic results: real T3 messages + synthetic voices

All 26 utterances succeeded in each of the three decode conditions (78 total
inferences). Selection, strictly own-thread prior contexts and three-voice Kokoro
audio were frozen before Whisper. Every variant uses the same fixed union of old
and new candidate terms plus common-word controls for TermFA; all 11 target labels
remain in the denominator, including targets missing from context.

Unhinted raw Whisper achieved TermAcc 6/11 (54.55%), TermFA 4 across 26 utterances
and WER 66/751 (8.79%). Replaying those identical raw hypotheses through old versus
new conservative **no-phone** fusion produced identical results: TermAcc 7/11
(63.64%), TermFA 4 and WER 64/751 (8.52%). The context filter therefore did not
improve this fixed-raw fusion ablation's accuracy or false alarms.

Actual old-hinted versus new-hinted Whisper achieved TermAcc 6/11 to 8/11
(54.55% to 72.73%), TermFA 9 to 5 (0.346 to 0.192 per utterance), and WER 58/751 to
40/751 (7.72% to 5.33%). On the 20 actual negative controls, false alarms fell
7 to 5; unhinted raw had 4. Effective decoder target transport improved 3/11 to
5/11, compared with inventory coverage 4/11 to 5/11. New hints improve on old
hints but still add one false alarm over unhinted decoding. **ASR hinting should
remain off by default; offer it only as an explicit opt-in.** The shared app route
owns that setting; this work changes the shared T3 candidate extractor.

Warm ASR p50/p95 were raw 529/820 ms, old-hinted 498/665 ms and new-hinted
519/652 ms. Shared startup took 4.159 s, GPU lock wait 1.005 ms, and all 78
inferences took 44.909 s wall time; the eval worker released the GPU at 17:54.
Mean fixed-raw no-phone fusion times were old 20.01 ms versus new 5.64 ms, as
measured in this single serial replay. They exclude ASR and context preparation.
The completed matched aggregate is local at
`D:/contextvoice-data/runs/s2-eval/t3-v4-acoustic-v1/summary.json`; replay aggregates
are in the v4 dataset's `replay-summary.json`. The 26 raw results are also archived
in portable `contextvoice.sprint2.hypothesis.v1` format at
`D:/contextvoice-data/runs/s2-eval/t3-v4-acoustic-v1/hypotheses.jsonl`. For this
script's `replay --hypotheses` interface, use the same directory's original
`raw-hypotheses.jsonl`, which retains top-level `id`, `text` and `words` fields.
Paired outputs, transcripts, hints
and audio remain private on D:, with no cloud calls or committed chat text.

This small 11-label evaluation uses actual native user-message excerpts spoken by
three synthetic English Kokoro voices. It establishes neither real-human speech
accuracy nor live-coding acoustic accuracy. Ordinary prose stays non-substitutable
in the new inventory; synthetic ASR can still hallucinate terms already present
in the fixed scoring union. No new dependencies, model downloads or paid calls
were required. The final extraction/provider regression suite passes 66 tests;
the lead separately reports 58 composer/session/live/latency integration checks.

## Broader native-message follow-up (v7)

Private native T3 user messages are read locally in read-only mode; CPU Kokoro
provides synthetic voices, and chat/audio/hypotheses remain private on D:.

The all-project frozen cohort has **36 distinct target-bearing messages / 85
labels plus 25 natural negative controls**, from **18 conversations across four
projects**. The available eligible native pool does not supply 100 positives;
the cohort is not padded. This measures native messages with synthetic voices,
not human speech. Selection excludes automated notifications and agent-authored
reports from both references and prior context. Each reference preserves an
unchanged contiguous 8–40-word excerpt and observed case. Independent literal
code/product/acronym labels remain in the denominator when context lacks them.

Both inventories use only that message's latest 20 complete chronological
conversation predecessors, sanitized, with no title, files, repository, current
reference or future messages. A predecessor above 64,000 characters makes the
target ineligible. Old/new inventories contain 10,870/805 terms, cover **9/85
versus 7/85** labels, and include 58/0 tracked junk entries. These are inventory
measurements; they do not establish acoustic improvements. Every acoustic and
pipeline variant must use the same per-row `fa_inventory` union, and report the
25 controls separately.

Seed 20261013 fixes selection, test split, contexts and one clip per message
before ASR. Eight existing CPU voices cover 23 clean, 23 rate (0.85/1.15), and
15 noise (SNR 15–25 dB) assignments. Audio is mono 16 kHz PCM16 and capped at
45 seconds. The first immutable 24-message increment was READY at 18:52:
`D:/contextvoice-data/runs/s2-t3/real-messages-synthetic-voices-v7-first24`.
The canonical 61-message directory is
`D:/contextvoice-data/runs/s2-t3/real-messages-synthetic-voices-v7`.
Full READY was published at **18:57:13 Amsterdam**, before the 19:00 checkpoint.
All 61 clips and frozen contexts passed integrity checks; audio totals 707.174
seconds and the longest clip is 36.303 seconds. All audio used CPU execution.
The acoustic worker owns raw, actual old/new hinted, ranking and decision/full
pipeline results; no genuine ASR errors are asserted before measurement.

For a new immutable freeze, use `scripts/context_t3_eval_s2.py freeze --metadata
D:/contextvoice-data/runs/s2-t3/native-metadata-v5.json --count 120 --controls 25
--root <new-D-directory>`, then `synth --root <same-directory>`. `checkpoint
--root <same-directory> --limit 24 --checkpoint-root <new-D-directory>` publishes
a completed increment of those same messages. Use the shared Python with this
worktree's `src` on `PYTHONPATH`. The provider/extractor/selection checks pass
69 tests, including reference provenance and strict complete-prior selection.
No new dependencies, model downloads, paid calls or GPU use were required here.
