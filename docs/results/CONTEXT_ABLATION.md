# Frozen 600-row production context coverage

Measured 2026-10-12 with the completed shared Python 3.12 environment on branch
`w/context-ablation`, after rebasing onto context-hardening merge `05082f3`.
Collector source hashes/pinned repository commits and all raw samples are in
`D:/contextvoice-data/runs/context-ablation/production-snapshot/snapshot.json`.
All ten clones were clean and pinned; every recollected standin bundle exactly
matched its frozen context. Three fresh interpreter runs per collector/repo agreed
on context content. No network/GPU/ASR/LLM calls, paid spend, or new dependencies.

## Coverage

Counts are target occurrences with exact case-sensitive membership. Every repo has
60 utterances. Production returns 500 terms per repo; frozen standin returns 100.
Standin full-bundle coverage is 100% in every group because it generated the targets.

| Group | Rows | Targets | Production full | Production top16 | Production top64 | Standin top16 | Standin top64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 600 | 985 | 558 (56.65%) | 46 (4.67%) | 184 (18.68%) | 213 (21.62%) | 757 (76.85%) |
| Dev | 420 | 741 | 412 | 39 | 132 | 180 | 581 |
| Test | 180 | 244 | 146 | 7 | 52 | 33 | 176 |
| Pilot-excluded test | 171 | 234 | 140 | 6 | 48 | 31 | 166 |
| click (test) | 60 | 71 | 71 | 1 | 23 | 11 | 52 |
| express (dev) | 60 | 144 | 144 | 2 | 22 | 67 | 144 |
| fastapi (dev) | 60 | 89 | 11 | 0 | 0 | 22 | 67 |
| flask (dev) | 60 | 91 | 86 | 19 | 46 | 18 | 75 |
| pydantic (dev) | 60 | 117 | 32 | 5 | 14 | 20 | 87 |
| pytest (test) | 60 | 96 | 7 | 0 | 0 | 10 | 65 |
| requests (dev) | 60 | 86 | 84 | 7 | 36 | 11 | 60 |
| rich (test) | 60 | 77 | 68 | 6 | 29 | 12 | 59 |
| vite (dev) | 60 | 126 | 30 | 3 | 11 | 30 | 94 |
| zod (dev) | 60 | 88 | 25 | 3 | 3 | 12 | 54 |

Production full context covers 273/543 distinct target strings and all targets for
315/600 rows. The other 285 rows have 427 missing target occurrences, preserved in
`missing_targets`. Production top16/top64 cover 21/97 distinct strings and completely
cover 11/85 rows. Standin top16/top64 cover 104/381 distinct strings and completely
cover 80/425 rows. The original character-only inspection found no prefilter
omissions at 16 or 64 (production top64 strings span 500–964 characters, below
the 1,500 cap). This does **not** establish actual Whisper transport: the engine
also bounds initial prompt and hotwords jointly to 192 BPE tokens. The top-k
counts above describe requested membership, pending the tokenizer audit below.

For example, the first zod request targets `InferOutput`, `InferInput`, `index.ts`,
and `z4Schema`; production retains only `index.ts`. Other missing examples include
`compileChild`, `route.ts`, `GET`, and `z4LibSchema`. The per-row list supports further
source inspection; absence alone does not distinguish ranking, traversal, intentional
source exclusions, or extraction differences. Do not change context using this list.

## Collection latency

Median wall milliseconds, three fresh interpreter collections each. Imports are
excluded from collection time and included in process wall time. Alternating collector
order controls one sequencing effect; OS caches and concurrent machine load remain
uncontrolled. These measurements are not a cold-storage benchmark. No application
context cache was used or measured.

| Clone | Production collection ms | Standin collection ms | Production process wall ms |
|---|---:|---:|---:|
| click | 666.10 | 52.35 | 1082.22 |
| express | 312.08 | 67.92 | 676.13 |
| fastapi | 1227.53 | 662.87 | 1610.35 |
| flask | 611.92 | 63.23 | 2738.01 |
| pydantic | 1957.40 | 322.97 | 2320.48 |
| pytest | 898.12 | 253.07 | 1224.40 |
| requests | 251.67 | 29.68 | 560.29 |
| rich | 868.16 | 135.14 | 1189.03 |
| vite | 1730.99 | 990.85 | 2060.90 |
| zod | 1224.92 | 258.74 | 3696.85 |

Sum of per-repo collection medians: production 9,748.87 ms, standin 2,836.81 ms.
Unequal extraction algorithms/budgets mean this is an observed cost comparison, not
an optimization regression. Context-hardening's separate 40-API probe and original
collector timing comparison ask different questions; its improved API retention does
not imply improved coverage of this standin-selected corpus.

## Artifacts, verification, limits

Ready paired view: `D:/contextvoice-data/datasets/synth-coding-production/manifest.jsonl`.
All 600 WAVs were hardlinked (zero copies), hash verified, and kept within the new
root with relative `audio/*.wav` paths. Manifest SHA256 is unchanged:
`20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d`.
Provenance, immutable bindings, file fingerprints, actual hint transport, and
diagnostic experiment policy are beside it. Original frozen fingerprints verified
before and after snapshot/view construction.

The final eligible holdout preserves 171 test IDs and excludes 9 pilot request
overlaps using the same normalized written/spoken union as the baseline owner.
No held-out ASR inference was performed. Targets are used for scoring only; all model
context/weights derive from production repo collection. Six offline tests cover exact
coverage, overlap normalization, independent context substitution, hardlink/copy
paths, mutation rejection/containment, and diagnostic evaluation retaining a missing
target without exposing truth to the pipeline. A seventh test checks actual hint
character truncation independently. Final suite: **7 passed in 0.94 seconds**.
Ruff check/format pass. The final verify command checked 615 production-view files,
1,215 original frozen files, and 11 frozen snapshot files successfully.

Synthetic requests are selected from standin terms, so this is a selection-dependent
coverage diagnostic. It establishes neither production relevance nor ASR accuracy,
WER, false-alarm rate, acoustic latency, or human dictation performance. The lead has
the paired-view run request for the baseline owner. No shared-file changes are needed
to use canonical diagnostic evaluation; harness reports should explicitly label it.

Reproduction and evaluation policy: [PRODUCTION_CONTEXT.md](../PRODUCTION_CONTEXT.md).
