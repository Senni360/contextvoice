# Hard real human speech mining

Worker `w/s2-hard-human`. All data/runs under `D:/contextvoice-data`; cloud/LLM $0.
This is an **ASR-error-conditioned stress set**, not representative accuracy.

`scripts/data_hard_human.py` prepares an all-sentence MIT pool, freezes supplied
manifests/context/splits, mines raw large-v3-turbo with `ctx=None`, and publishes
immutable increments. GPU model residency uses the existing guarded `session()`;
default windows 100 seconds active inference / 128 clips, releasing model/lock between batches.
Initialization and a single call can exceed the window; checked between calls.
The Python process remains alive, so CUDA DLL imports are reused between batches.

Set `PYTHONPATH=C:/Users/senni/contextvoice-wt/s2-hard-human/src` and use
`D:/contextvoice-data/venv/Scripts/python.exe` for these commands:

```powershell
python scripts/data_hard_human.py mit-pool --output D:/contextvoice-data/datasets/s2-hard-human-mit-pool-v1
python scripts/data_hard_human.py freeze --manifest D:/contextvoice-data/datasets/s2-hard-human-mit-pool-v1/manifest.jsonl
python scripts/data_hard_human.py mine
python scripts/data_hard_human.py publish --output D:/contextvoice-data/datasets/s2-hard-human-v001
```

Use a new `--run` when adding pools; frozen metadata is never extended in place.
Incoming READY markers resolve to manifests passed to `freeze --manifest`.
Add `--reuse-hypotheses PREVIOUS/pool-heard.jsonl` to carry identical-audio raw
predictions across pool expansion without re-running ASR. Default mining runs
target-bearing candidates before any empty-target rows; `--all-clips` includes
the latter. Both full pool and target-bearing denominators are retained.
`pool-heard.jsonl` flushes after each clip; `RAW_READY.json` and `PROGRESS.json`
update after each released batch. Final dataset includes evaluator v1 raw rows in
`hypotheses.jsonl`, all cohorts in `manifest.jsonl`, hard-only
`lexical-manifest.jsonl`, and fixed per-clip `fa-inventory.jsonl`.
Dataset label for replay is `hard-human`; records preserve original pool IDs.

Context is frozen before ASR and error selection. MIT uses fixed computing/name
vocabulary evidenced by its abstract or **all complete preceding captions**;
current/future captions never supply context. Early known terms stay available.
Source/speaker dev/test is predefined and checked across input pools. Test is
never used to tune corrections. Negative controls preserve successful raw cases.
Lexical missing terms are separate from case/spacing/punctuation-only misses;
canonical alias changes belong to formatting, not acoustic headline gains.
Generic `OK` is excluded from the lexicon; compound punctuation (`chip-set`
versus `chipset`) cannot manufacture a lexical miss. Hard manifests score only
the lexical missing targets; records preserve the complete original target list.
`publish --reference-review FILE` excludes caption doubts without modifying raw
predictions or contexts. Concurrent raw reads use only complete flushed rows.

Labelled speakers/stage directions are excluded. High-WER (>55%) references are
flagged for caption/timing review and excluded from publication. Publisher
references are not independent human listening: obvious typos/on-slide unspoken
text must be flagged before admission, never counted as ASR wins. Provisional
increments explicitly retain that limitation. No silence padding or synthetic
noise is used. Original MIT refs and CC BY-NC-SA 4.0 license are preserved in
records; incoming pool source/license evidence is provided by data workers.

Report pool denominator, attempted/successful/failures, raw hits/targets, FA,
lexical/formatting/control sizes, DEV/TEST counts, and actual paired correction
gains. Do not pad a 150 target with formatting cases. ContextVoice gains are
unmeasured until paired CPU evaluation consumes the same saved hypotheses.

First immutable increment: `datasets/s2-hard-human-v000`, discovered through
`runs/s2-hard-human/READY.json`: 5 lexical DEV clips (NXT→NXD once, NITE→Night
four times), 20 controls (10 DEV/10 TEST), 7 formatting cases. No lexical TEST
yet. One ambiguous indexing caption and one high-WER NOM case were excluded.
No paired gains claimed; references screened against published toolkit naming,
not independently listened. This increment supports immediate CPU DEV replay.

At 17:49 the first full target-bearing expanded pass completed: 1,877/1,877
positives, plus 20 reused empty-target rows; all 1,897 ASR rows succeeded.
Qualified classifier target inventory: 1,993/2,364 raw hits, FA62, WER4,251/43,512.
Those are quality numbers for the attempted conditional pool, not a population.
The accessible frozen pool contained 6,894 clips; empty-target audio was skipped.

Current immutable `s2-hard-human-v003`: **125 unique lexical clips / 141 targets**,
94 technical (DEV85/TEST9) and 31 parliamentary named-entity cases (DEV14/TEST17),
plus 20 controls and 30 formatting/inflection cases. Technical and public-name
lexical manifests are separate; do not combine their quality headlines.
Simple ID/IDs and URL/URLs inflections are a distinct non-headline bucket.
14 duplicate speech recordings were removed. AMI selection counts a source
meeting/speaker/word-index span once across overlapping crop/group variants;
source word lists/components and original records pointers are preserved.
Publisher doubts (Raamon/Cahal, uncertain Cannell/Chase, possible board insertion,
unclear indexing, obvious never/network caption error) are excluded.

The next frozen `runs/s2-hard-human/expanded-v3` has 6,686 deduplicated accessible
clips, 2,187 target-bearing candidates, 1,883 identical-audio predictions reused,
and 324 new positives remaining (227 AMI groups, 97 talk clips). All contexts
were frozen before new ASR. The miner released the GPU at 17:49 for the lead's
17:50–17:55 synthetic T3 context evaluation window; source preparation is CPU.
