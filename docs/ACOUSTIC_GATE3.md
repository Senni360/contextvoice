# Exact proposal acoustic bridge

`contextvoice.acoustic_verify.proposal_bridge` supplies optional teacher-forced
evidence to the independently owned S proposal gate. It adds no app/default
changes, network calls, ASR calls or paid dependencies. Installed apps and their
original data are never inspected by this module.

```python
from contextvoice.acoustic_verify.proposal_bridge import make_proposal_callback
from contextvoice.resolve.proposal_gate import gate, proposal_spans

callback = make_proposal_callback(
    audio_mono16k, raw, whisper_engine,
    spans=proposal_spans(raw.text, proposed), language=clip_language,
)
result = gate(raw, proposed, prior_context, acoustic=callback)
aggregate = callback.summary()
```

Omitting `spans` constructs a lazy callable; its first call scores that span.
The optional `language` hint accepts en/nl/mixed/undetermined; without it a
function-word heuristic inspects the raw text. This is not spoken-language gold.
Dutch, mixed and undetermined clips abstain before English teacher forcing.
Batching prepares at most 16 independent exact rewrites in one engine session.
The callback returns a mapping with `accepted`, `measured`, `audio_mean_delta`,
`audio_local_delta`, `status`, `policy_id`. S consumes only its three evidence
fields. Unsupported inputs return `accepted=None, measured=False`.

The adapter acquires the engine mutex, `gpu_lock()`, then its session, maintaining
the engine's lock order. GPU contention abstains immediately by default;
`ProposalAcousticConfig(lock_timeout=...)` can allow a bounded wait. An existing
same-thread session is reentrant. No borrowed backend/encoded audio is retained
after scoring. The callback does not close or stop another application's engine.

Requirements: finite floating mono 16 kHz audio up to 30 seconds, English
large-v3-turbo/turbo on CUDA float16. No guessed crops for longer audio. Stale
offsets, insertions, deletions, identical token sequences and excess proposals
abstain. Private state is omitted from repr/aggregate summaries. Exceptions are
reduced to fixed status strings.

The policy `s3-proposal-acoustic-engineering-v1` compares the original transcript
against one exact rewritten span, including three common continuation tokens.
Default support requires both mean and summed local token log-probability delta
>= 0. These are engineering thresholds fixed before replay; no calibration or
automatic safety claim. Whisper teacher forcing includes a language prior and
tokenization effects; positive evidence is **not a correctness probability**.
The caller's phonetic/structural gate remains responsible for edit eligibility.

## Commands

From this worktree in PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/acoustic_proposals -q --basetemp D:\contextvoice-data\tmp\s3-acoustic-check
& D:\contextvoice-data\venv\Scripts\python.exe scripts/acoustic_proposal_replay.py --records D:/contextvoice-data/runs/s3-u-eval/records.jsonl --arm <saved-arm> --raw-arm <saved-raw-arm> --output D:/contextvoice-data/runs/s3-acoustic/dev-v1
& D:\contextvoice-data\venv\Scripts\python.exe scripts/acoustic_proposal_replay.py --app-baselines --changed-only --language en --limit 12 --output D:/contextvoice-data/runs/s3-acoustic/app-baselines-en-dev-v2
& D:\contextvoice-data\venv\Scripts\python.exe scripts/acoustic_proposal_replay.py --records D:/contextvoice-data/runs/s3-u-eval/records.jsonl --arm elevenlabs/scribe-v2 --raw-arm app-original --changed-only --language en --limit 8 --warm-session --max-wall-seconds 300 --output D:/contextvoice-data/runs/s3-acoustic/scribe-warm-en-dev-v1
```

Replay requires S's `proposal_gate.py`, now reviewed on main. Inputs, audio and
private `records.jsonl` are restricted to D:/contextvoice-data. Output includes
both gates, failures, source-family exclusions (including Whisper for acoustic),
component latency and change/coverage counts. No labels enter gate inference.
`summary.json` is aggregate-only. Accuracy requires separate independent silver
references or future explicit user gold; sent T3 text never supplies references.
The saved records can be passed to U-eval's one-command gold rescorer when the
user fills the forty-clip review pack.

Independent silver scoring recomputes strict normalized exact-agreement
references after excluding the scored engine family and every upstream family:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/acoustic_proposal_silver.py --records D:/contextvoice-data/runs/s3-acoustic/scribe-vs-app-raw-en-dev-v1/records.jsonl --output D:/contextvoice-data/runs/s3-acoustic/scribe-silver-dev-v1
& D:\contextvoice-data\venv\Scripts\python.exe scripts/eval_user_bakeoff_gold.py --output D:/contextvoice-data/runs/s3-acoustic/gold
```

The silver command runs standalone with at least two independent context-free
family votes, a strict majority, and within-family disagreement abstention.
App/derived/hinted paths cannot vote; exact term spelling also needs two votes.
The gold command requires U-eval's reviewed script after lead integration, uses
the shared review pack and answers, and reports agreement with silver; it cannot
produce user-gold scores until answers exist. Optional `--policy u-exact` and
`--policy u-medoid` use U's reference factory once integrated; the medoid policy
is an explicit diagnostic choice, never a gold substitute. Separate strata retain
failures in scored denominators and exclude unsupported-language skips.

Contextual replay includes only manifest clips with nonempty strictly preceding
T3 associations; timestamp-only association remains provisional. Both Handy
`transcription_text` and `post_processed_text` survive as distinct unchecked
baseline fields. The `--app-baselines` command treats processed app output as
proposals, independently of cloud engines; this diagnoses gating coverage and
does not establish accuracy. `--changed-only` is a disclosed replay selection,
never population accuracy. Replay runs serially and reports separate language
strata. Dutch phonetic replay uses Dutch G2P; Dutch audio scoring abstains.
Mixed/undetermined items remain saved as skipped and are excluded from any
English-specific accuracy denominator. Failed records retain family exclusions.

## Validation and measurements

Initial offline validation: **24 passed**, 0.30 seconds; synthetic public text,
fake teacher-forced backend, no GPU/network. Tested exact-span fidelity,
batched sessions, cache isolation, bounded work, stale offsets, insertion/deletion
abstention, invalid/long audio, negative evidence, GPU contention, sanitized model
failures and release. This establishes plumbing, not acoustic accuracy.

Follow-up validation: **39 bridge/replay tests passed**, 0.86 seconds. Real S
callback mapping integration plus legacy acoustic/gate suites: **105 passed**,
5.92 seconds before four additional replay tests. Regression checks cover the
audio loader's `(audio, duration)` return, language abstention/strata, distinct
raw/processed fields, prior-context exclusion and sanitized failed-record
dependency exclusions.

`--warm-session` times startup separately and retains only this cohort's engine
under `gpu_lock()`. It releases on completion or exceptions and publishes its own
PID/status to `process.json`; no installed app is stopped. The wall budget is
checked between jobs; a native model call cannot be interrupted by that check.
Use only the coordinated acoustic GPU slot, then hand the slot to product.
`protocol.json` freezes selected ids, manifest/source digests and thresholds before
inference; records include the exact gate configuration.

First real Dutch diagnostic: four changed DEV clips with genuine prior context,
11 proposal spans; phonetic accepted 5, acoustic gate accepted 2 case/format
spans, **zero acoustic measurements**. Three outputs differ between gates.
English teacher forcing never ran on these Dutch clips. These are coverage
counts on unchecked app outputs, not term misses, wrong-change counts or gold.

Silver TermAcc/WER and Stop -> editable text: **not measured yet**. Real-clip
coverage and initial GPU timings are reported below. Genuine wrong changes:
**unmeasured without user gold**.
Private61, if replayed, is a retrospective synthetic-voice diagnostic only.
No dependencies added and no shared-file changes requested.

Further real DEV measurements (same engineering thresholds, no labels):

- English unchecked app post-vs-raw: 12 changed contextual clips, 24 proposals;
  phonetic accepted 13, acoustic gate accepted 10 (including safe case/format).
  Two acoustic pairs were measured and both vetoed; 8 spans yielded to busy GPU,
  13 insertion/deletion spans abstained, 1 span exceeded the 30-second audio cap.
  Three gate outputs differ; neither direction establishes correctness.
- The **single measured English batch** took 1,999.76 ms forced scoring and
  132,352.28 ms including cold model/session overhead. All 12 clips give
  p50 0.455 ms / p95 59,558.82 ms, but this distribution includes abstentions
  and skips and cannot describe supported scoring latency. This cold path misses
  the speed target. Warm product performance and Stop -> editable remain unmeasured.
- OpenRouter Scribe-vs-app-raw: 5 changed contextual English clips, 20 proposals;
  phonetic accepted 10, acoustic accepted 8 case/format spans. Zero acoustic
  measurements: 12 semantic spans yielded to busy GPU and 8 insertion/deletion
  spans abstained. Two gate outputs differ. The 16-source DEV selection contains
  9 prior-context clips; 7 no-context clips were excluded from contextual replay.

Private outputs: `D:/contextvoice-data/runs/s3-acoustic/` (app-baselines-en-dev-v2,
app-baselines-nl-dev-v1, scribe-vs-app-raw-en-dev-v1). Initial en-dev-v1 contains
explicit sanitized failures from the fixed audio-loader mismatch, and is
superseded by en-dev-v2. No failed run was silently rewritten.

Validation after these additions: **110 combined bridge/replay, legacy acoustic,
and S-gate tests passed**, 10.37 seconds; **3 independent-silver helper tests
passed**, 0.08 seconds. No paid/cloud calls, new dependencies or shared edits.
Latest complete owned suite: **43 passed**, 1.14 seconds. Callback aggregate
timings separate session setup/release from forced scoring; no borrowed backend
is retained between utterances. Saved derived gate arms explicitly cannot vote
as independent silver engines.

Latest independent strict-silver rescore on the partial cloud sweep: **3/5
Scribe contextual DEV clips** supplies an independent reference after excluding
ElevenLabs/app/Whisper. Both gate outputs have **0/100 word errors** on those
three clips; **0 agreed prior-context targets**, so TermAcc is unmeasured. Two clips
are excluded for insufficient independent agreement. This tiny agreement proxy
does not establish accuracy, safety or an acoustic benefit (its acoustic pairs
were unavailable). User-gold and held-out accuracy remain pending. The standalone
reference helper has **5 tests passed**, including family independence,
non-voting hinted/derived paths, conflict abstention and failed-output denominators.
Standalone policy (204 source records) and reviewed U exact policy (226 records)
agree on these results. Their private source snapshots are retained for replay.
Latest owned suite **46 passed**, 1.09 seconds, lint clean; warm session exception
release is covered. Shared gold-rescore smoke succeeded on blank reviews:
**0 completed gold answers, 75 arms, 45 saved files**, memory skipped for the smoke.
Default future command ingests explicit reviews; no sent-message learning.

## Final warm DEV diagnostic

Coordinated exclusive GPU slot after V-stream/V-fast, released **19:02:07 CEST**.
Same five changed English Scribe-vs-app-raw contextual clips; 20 proposed spans.
The latest reviewed S gate/source hashes are frozen in this run's protocol.

- **10 acoustic pairs measured** in four batches: 1 supported, 9 vetoed. Eight
  insertion/deletion proposals abstained and 2 exact case-only edits skipped
  unnecessary teacher forcing. Phonetic accepted 5 spans; acoustic gate accepted
  3 spans, including case/format. Two outputs differ; correctness is unknown.
- Measured acoustic component **p50/p95 461/695 ms**, forced score **460/693 ms**.
  Startup **5,081 ms**, entire five-clip cohort **7,680 ms**. Warm ownership kept
  model startup outside per-clip scoring; every job ran serially. This is a real
  audio/text compatibility component measurement, **not Stop -> editable**.
- Independent U exact silver, snapshot **392 source records**, excludes
  ElevenLabs/app/Whisper: **3/5 clips scoreable**, both gates **0/100 word errors**,
  **0 agreed targets**. TermAcc and genuine wrong changes are unmeasured. Two
  clips lack independent exact agreement. No acoustic accuracy benefit established.
- Only English received teacher forcing. The separately reported Dutch clips
  had zero acoustic measurements; mixed/undetermined strata abstain. No
  English-forced Dutch term misses are counted. Held-out TEST scoring is pending
  frozen source outputs; engineering thresholds were unchanged for these replays.

Private warm outputs are in `D:/contextvoice-data/runs/s3-acoustic/scribe-warm-en-dev-v1/`.
`process.json` confirms the owned model session closed; product received the next
slot immediately. Reference/input snapshots remain under D: and no private text
was committed. Latest owned validation **47 passed**, 1.20 seconds; lint clean.
No dependencies, shared-file edits, cloud calls or spend. The product must
forward both clip language and batched spans to this optional callback; all
rejected proposals remain available to its agent annotation path. No default
promotion or user-gold safety claim.
