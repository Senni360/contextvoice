# Cached AMI real-human mining pool

Owner: `w/s2-ami-pool`. No inference, GPU, LLM, paid calls, or new dependencies.
The builder reuses four cached IHM upstream test parquet shards and the manual
AMI 1.6.2 annotation archive. Sources remain unchanged.

AMI corpus audio and annotations are [CC BY 4.0](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml),
attributed to the AMI project consortium / Jean Carletta et al., *The AMI Meeting
Corpus*. [Source](https://groups.inf.ed.ac.uk/ami/corpus/);
[mirror](https://huggingface.co/datasets/edinburghcstr/ami), revision
`46f28f2503e2ec48f8867a84eef356c70476beab`. Changes: selecting clips, converting
to mono PCM16 16 kHz, recovering verified manual case and acronym notation,
and attaching frozen context and metadata. Real human meeting speech; no TTS.

## Run

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/s2-ami-pool/src'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/data_ami_pool.py --limit 1000
# Expand without overwriting the first immutable pool:
& D:/contextvoice-data/venv/Scripts/python.exe scripts/data_ami_pool.py --output D:/contextvoice-data/datasets/s2-ami-pool-full --ready D:/contextvoice-data/runs/s2-ami-pool/READY-full.json
```

Default first pool: `D:/contextvoice-data/datasets/s2-ami-pool`.
Consumer pointer: `D:/contextvoice-data/runs/s2-ami-pool/READY.json`.
Omit `--limit` to include every manually aligned row in the 4–20 second window,
including no-target controls. The optional first subset uses family/speaker
round robin, not target transcript filtering. Existing output cannot be replaced.

## Consumer files

- `manifest.jsonl`: standard architecture schema (`id`, `audio`, `text`, `spoken`,
  `context_id`, `target_terms`, `source`, `speaker`, `split`).
- `contexts/<id>.json`: exact frozen task abstract and vocabulary, plus all
  completed verified previous same-meeting turns ending at least 50 ms before
  the current clip. Overlapping, current, future and mismatched turns are excluded.
- `records.jsonl`: aligned row IDs, upstream caption/audio ID, timing and speaker,
  source parquet, exact XML member and word indices/text/timings, conversion,
  previous-turn IDs/times, first prior name evidence, per-row license and prior
  exposed speaker sources. The full expansion also identifies exact prior audio
  overlap with each earlier manifest.
- `vocabulary.json`: exact fixed task vocabulary, technical/acronym candidates,
  and prior-name candidate spellings. Name candidates enter a clip context only
  after their spelling appeared in completed verified prior dialogue.
- `mining_order.json`: candidate IDs ordered with technical/acronym/name targets
  first, other targets second, and no-target controls last. Candidate membership
  is not evidence of an ASR error.
- `provenance.json` / `READY.json`: source/split rules and measured inventory.

Fixed vocabulary covers remote-control product engineering and corpus annotation
software: LCD/PCB/LED, XML/XSLT/API/NXT/NITE/NOM, Java/JavaDoc, infrared,
microcontrollers, thermoplastics, metadata and search terminology, among others.
Vocabulary is independent of the current target caption. Proper-name spelling
comes from earlier manual dialogue; never infer it from the current clip.

## Split and measurement rules

Roles are assigned before duration or term filtering:

| Role | Whole families | Speakers |
| --- | --- | --- |
| DEV | EN2002, IS1009 | 8 |
| TEST | ES2004, TS3003 | 8 |

The families and speakers are disjoint across these derived roles. Every family
was represented in earlier AMI datasets: EN2002/ES2004 in `ami-technical-test`,
IS1009/TS3003 in `s2-tech-secondary`. This is an **existing-source derived stress
diagnostic**, not an official AMI benchmark or a blind source holdout. The original
upstream test labels remain recorded; earlier audio can recur and is disclosed.

Reference words must lexically match the parquet caption under the secondary
builder's manual-word midpoint rule. XML casing is retained; underscore-spelled
acronyms are rendered as written acronyms. Publisher uppercase alone is not
hardness: the harness must put case-only differences in a formatting bucket.
Only actual lexical term errors qualify for the hard-human headline. No ASR
outcomes or number of genuine errors are measured by this worker.

Initial cache inventory: 12,643 upstream rows; 2,715 duration-eligible rows before
manual lexical matching. Final delivered counts are recorded below after build.

First batch delivered at approximately 17:14 CEST: **1,000 clips**, DEV504/TEST496,
16 speakers, 6,650.480125 seconds (110.84 minutes); 208 target-bearing clips,
262 target entries, 81 technical/acronym/name candidate clips (86 entries).
Family counts: EN2002 252, IS1009 252, ES2004 252, TS3003 244. These candidate
counts are not ASR error counts. Manifest SHA256:
`6f957bdbd86cf54e3951d949593547c243e8c6fcadc98a8c590e5e6abf946992`.

Validation: the builder's complete manifest/context/WAV validation succeeded;
11 offline tests across this builder and the reused secondary builder passed.
