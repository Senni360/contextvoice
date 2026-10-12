# Full frozen human evaluation

READY_PUBLIC_HUMAN_FULL — exact-identity cache audit/replay; 2026-10-12, $0.

All 400 human clips / 800 variant outcomes succeeded: LibriSpeech 240 + AMI 160,
3232.65519 audio seconds. Predictions were independently
rescored after exact audio/context/model/backend/dependency/ASR-source/fusion-config
and payload-hash checks; plain and replayed aliases match producer 400/400 each.

Plain → current conservative aliases:

- LibriSpeech WER 167/5560 = 3.004% → 3.004%; no TermAcc targets.
- AMI strict TermAcc 0/201 → 0/201; case-folded lexical 198/201 = 98.507% → 198/201.
- AMI WER 276/3400 = 8.118% → 8.118%.
- AMI strict FA 0 → 0; lexical FA 1 → 1 (0.00625/clip). DESIGN versus reference DESIGNS already occurs in plain.
- Text/case-folded changes 0/0; case-only changes 0; new lexical false insertions 0.

Recorded producer ASR: 441.957s, stage RTF 0.1367.
Current replay/audit wall: 18.684s, RTF 0.00578;
paired replay-record wall RTF 0.00067. These are separate measurements.
Producer cold/warm startup is not separated. Dataset/variant stages remain in report.json.

Duplicate fresh inference stopped at 209 completed clips; all retained,
excluded from full-audit latency. Its cold model load 24.419s,
first ASR 11.986s, warm 208 ASR RTF
0.1277. Shared CPU/GPU-worker contention; not isolated latency. Windows shared-host snapshot: 40% CPU at 2026-10-12T17:23:33.7211177Z.

CPU2/inter1, chunk20s, unquantized Parakeet pin `8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce`.
All 400 word-metadata records / 8929 words passed bounds,
monotonicity and probability validation. Word ends inferred; raw tokens not retained separately.

Safe PipelineInput/audio/context only at inference; references/targets only for scoring.
Identical context and verified single ASR payload per pair. No hints API, phones/G2P audio,
LLM, GPU, downloads/install, microphone or paste. AMI uppercase and overlapping labels
limit strict TermAcc interpretation. Licenses/selection: docs/DATASETS.md.

Shared Python, `PYTHONPATH=<worktree>/src`: `scripts/public_human_audit.py --run-dir <fresh-D-path>`;
then `scripts/public_human_report.py --run-dir <same>`.
Evidence: `D:\contextvoice-data\runs\public-human\full-cache-audit-v3`: full hashes, outputs/scored JSONL, report, analysis, READY.
14 offline tests/Ruff passed; dependencies/shared changes: none.
