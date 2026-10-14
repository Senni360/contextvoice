# Group A — local decode-time experiments

Status: running; aggregate results and final recommendation pending worker review.
Lead branch: `w/s3-ga-summary`; no merges into main.

## Setup
- Four GPT-6.1 Sol/high workers, isolated `w/s3-ga-{trie,parakeet,adapt,eval}`.
- Worktrees: `C:/Users/senni/contextvoice-wt/s3-ga-<track>`; root checkout untouched.
- Private artifacts/models/checkpoints: `D:/contextvoice-data/sprint3-groups/A/`.
- Shared RTX 3060 12 GB: repo `gpu_lock()` for every GPU operation, <=10 min chunks.
- Read `sprint3-coordination/gpu-priority.md` before every chunk; obey windows.
- After the 19:54 host commit-limit OOM, only trie may load a model; processes exit per chunk.
- Other workers and lead use text/stdlib/numpy only; no resident servers or full test suites.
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

## Dropped tracks after memory incident
- LoRA: saved rank-8 decoder query/value adapter after 16 optimizer steps / 32 clips.
- Measured training chunk: 65.75 s GPU lock, peak allocated VRAM 1.65 GiB; loss 0.627.
- Frozen subset: 392 training / 19 validation / 30 Handy date-test clips, <=30 s each.
- These labels are app pseudo-labels; zero independent labels in the frozen adaptation subset.
- Held-out gain, TermAcc, false insertions, WER and inference latency are **not measured**.
- Parakeet: native phrase-boost adapter built; checkpoint download failed with `MemoryError`.
- No Parakeet accuracy or GPU latency result. Neither dropped track supports a deployment claim.

## Merge instructions
Pending lead review of measured results and branch commits.
All changes remain opt-in research modules/scripts; shared product files are not edited.
