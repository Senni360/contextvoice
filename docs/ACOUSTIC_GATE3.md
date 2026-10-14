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
    spans=proposal_spans(raw.text, proposed),
)
result = gate(raw, proposed, prior_context, acoustic=callback)
aggregate = callback.summary()
```

Omitting `spans` constructs a lazy callable; its first call scores that span.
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
```

Replay needs S's `proposal_gate.py` after lead integration. Inputs, audio and
private `records.jsonl` are restricted to D:/contextvoice-data. Output includes
both gates, failures, source-family exclusions (including Whisper for acoustic),
component latency and change/coverage counts. No labels enter gate inference.
`summary.json` is aggregate-only. Accuracy requires separate independent silver
references or future explicit user gold; sent T3 text never supplies references.
The saved records can be passed to U-eval's one-command gold rescorer when the
user fills the forty-clip review pack.

## Validation and measurements

Initial offline validation: **24 passed**, 0.30 seconds; synthetic public text,
fake teacher-forced backend, no GPU/network. Tested exact-span fidelity,
batched sessions, cache isolation, bounded work, stale offsets, insertion/deletion
abstention, invalid/long audio, negative evidence, GPU contention, sanitized model
failures and release. This establishes plumbing, not acoustic accuracy.

Real recordings, silver TermAcc/WER, GPU latency and Stop -> editable text:
**not measured yet**. Genuine wrong changes: **unmeasured without user gold**.
Private61, if replayed, is a retrospective synthetic-voice diagnostic only.
No dependencies added and no shared-file changes requested.
