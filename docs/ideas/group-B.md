# Group B — local user-voice synthesis

Sprint 3, 2026-10-14. Work in progress; final measurements will replace this checkpoint.
Build stops 22:45 CEST; final summary push is due 23:00.

## Scope and privacy

Zero-shot local XTTS-v2 cloning of the user's Dutch-accented English; no audio,
voice embeddings or private transcripts are uploaded or committed. No OpenRouter spend.
Artifacts are under `D:\contextvoice-data\sprint3-groups\B\` (30 GB cap).
Only Group B worktrees are edited; root checkout and installed apps remain read-only.
Every GPU chunk uses `gpu_lock()`, checks `sprint3-coordination/gpu-priority.md`
before and after acquisition, and releases the GPU within ten minutes.

## Data and label limits

Five unclipped English conditioning clips, 7.26–10.08 seconds each, from August 22/31.
Twenty-four distinct heldout real clips are from September 12–26; no reference overlap.
Audio selection is automatic; speaker similarity does not establish accent fidelity.
Real app transcripts are unchecked baselines, not user gold or independent consensus.
Synthetic labels record exact requested written/spoken text; TTS may still mispronounce,
omit or insert words. ASR agreement cannot promote a synthetic label to user gold.
The future hand-labelled review pack remains the only real gold.

## Planned deliverable

`uservoice_v1/manifest.jsonl`: relative PCM16 mono WAV path, exact requested text,
spoken form, targets, traps, condition, language, source/family and frozen split.
Controls, coding vocabulary and private61 intended texts retain source provenance.
Text families and audio conditions remain in one split; private61 stays test-only.
Matched real-text clones and multiple standard TTS voices support the realism pilot.
Full local Whisper large-v3 is the primary paired check; turbo results stay separate.

Package check (no GPU):

```powershell
$env:PYTHONPATH="$PWD\src"
& D:\contextvoice-data\venv\Scripts\python.exe scripts/uservoice_package.py --hash-audio
```

The check rejects missing/truncated audio, unsafe paths, target/trap label errors,
split leakage and a Group B footprint at or above 30 GB; it saves a local hash inventory.
Initial package-check tests: 12 passed offline, no network/GPU.

## Branch ownership

`w/s3-gb-clone`: local TTS and conditions; `w/s3-gb-texts`: pool and native loader.
`w/s3-gb-similarity`: references and speaker comparison; `w/s3-gb-baseline`: ASR checks.
`w/s3-gb-summary`: package audit, integration review and this report. No merge to main.
Speaker cosine, WER, TermAcc, false insertions and delivered clip count: not yet measured.
