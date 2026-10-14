# Group A — local decode-time experiments

Status: running; aggregate results and final recommendation pending worker review.
Lead branch: `w/s3-ga-summary`; no merges into main.

## Setup
- Four GPT-6.1 Sol/high workers, isolated `w/s3-ga-{trie,parakeet,adapt,eval}`.
- Worktrees: `C:/Users/senni/contextvoice-wt/s3-ga-<track>`; root checkout untouched.
- Private artifacts/models/checkpoints: `D:/contextvoice-data/sprint3-groups/A/`.
- Shared RTX 3060 12 GB: repo `gpu_lock()` for every GPU operation, <=10 min chunks.
- Read `sprint3-coordination/gpu-priority.md` before every chunk; obey windows.
- Local only; $0 cloud budget. Existing user copies read-only.

## Evaluation contract
- Main frozen user corpus: 639 dev / 77 date-held-out test recordings.
- App raw and Haiku outputs are unchecked baselines; no claim of user gold.
- Adaptation excludes main test and every user-review-pack clip before fitting.
- Use main silver labels only with label-engine provenance and circularity disclosure.
- Public fresh219 retains sprint 2 source freeze, contexts and false-alarm inventory.
- Tune on dev; report TermAcc, term false insertions, WER and warm p50/p95 latency.

## Tracks
- Whisper prefix-trie shallow fusion with cancellation of unfinished bonuses.
- NeMo Parakeet TDT/CTC word boosting or CTC word spotting.
- Whisper LoRA personal voice adaptation, with honest pseudo-label limitations.

## Merge instructions
Pending lead review of measured results and branch commits.
All changes remain opt-in research modules/scripts; shared product files are not edited.
