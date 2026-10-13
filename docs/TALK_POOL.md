# Sprint 2 public-talk pool

CPU-only importer owned by `w/s2-talk-pool`. No model calls, GPU, secrets,
paid services, nested workers, or new dependencies. All source/data/run files
are under `D:/contextvoice-data`.

## Sources and licenses

- **VoxPopuli English public parliamentary speeches**: [publisher repository](https://github.com/facebookresearch/voxpopuli),
  [ACL 2021 paper](https://aclanthology.org/2021.acl-long.80/).
  The publisher [license table](https://github.com/facebookresearch/voxpopuli#license)
  expressly gives **CC0** for *VoxPopuli Data*, including the released speech,
  while code/models are separately CC BY-NC 4.0. We use released data, no copied
  upstream code or model. Attribute European Parliament and Changhan Wang et al.
  This is real human public speech, predominantly policy rather than developer dictation.
  Names/acronyms and occasional technical vocabulary provide a distinct pool.
- Audio mirror: [facebook/voxpopuli](https://huggingface.co/datasets/facebook/voxpopuli),
  pinned conversion revision `db0a600a0776f910769e9dc1fdd7f218e8f78a45`.
  English test `936,355,804` bytes and validation `928,462,005` bytes;
  combined **1,864,817,809 bytes**. Optional first accented English shard:
  `2,471,743,754` bytes; combined **4,336,561,563 bytes**, not an unbounded archive.
  Checksums use the publisher HF LFS SHA256 when fetched by the CLI.
- Independent timed manual transcript metadata:
  [asr_en.tsv.gz](https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_en.tsv.gz),
  **62,957,020 bytes**. Ignore publisher `decoded`, `cer`, `wer` entirely;
  never use those errors for vocabulary or sampling.
  Accented speech has its own [gold transcript/timing metadata](https://dl.fbaipublicfiles.com/voxpopuli/annotations/asr/asr_en_accented.tsv.gz)
  (**1,318,536 bytes**); do not substitute ordinary English text for accented
  human transcripts. Both primary and mirror gold flags must qualify.
- **Skipped TED/TED-LIUM**: [TED's current terms](https://www.ted.com/about/our-organization/our-policies-terms/ted-com-terms-of-use)
  expressly restrict AI evaluation absent separate written licensing. No TED audio downloaded.
- **Skipped Earnings-22**: [actual release license](https://raw.githubusercontent.com/revdotcom/speech-datasets/main/earnings22/LICENSE.md)
  licenses *transcripts and associated text files*, not the recordings. The
  [publisher paper](https://arxiv.org/html/2203.15591) describes audio aggregation
  with a fair-use rationale. That is not an explicit audio research license.
  SPGISpeech requires a research agreement; no agreement accepted or audio fetched.
  ContextASR-Bench synthetic audio excluded.

## Construction

Only mirror rows marked `is_gold_transcript=True`, with known speaker IDs and
exact agreement between mirror `raw_text` and primary `original_text`, qualify.
Original text/casing is retained verbatim in scoring references and records;
no target spelling is substituted. Reject bracketed stage directions, parenthetic
labels and replacement characters in candidate references. The source is manual
parliamentary text with **automatic alignment/segmentation**, not independently
verified verbatim audio. That residual alignment/reference risk must remain visible.

Group complete speeches by primary session + paragraph + speaker. Assign the
entire global speaker family to dev or test using a fixed SHA256 rule **before
selection**. Every source speech follows its speaker. Parliamentary recording
sessions can contain distinct speakers' speeches in both splits; individual whole
speech sources and lecturer families never cross. This is a derived split, not the
official VoxPopuli test/dev score.

Contexts use only completed segments of that same speech/speaker whose primary
end time is at least 50 ms before the candidate start. Extract literal names,
acronyms and uncommon long words from that earlier manual text; offer at most 200
terms and 4,000 snippet characters. No current/future transcript, publisher ASR
output, entity list or scoring targets enter context. Freeze context and SHA256
first, then identify target occurrences in the current reference. Case variants
are literal scoring targets, not evidence of lexical hardness. Select broadly,
prioritizing term-bearing candidates without any inference results. Decode actual
audio headers and retain **4–20 seconds**, mono 16 kHz PCM16 WAV.

The pool is **not confirmed hard**. The raw miner should evaluate without context,
then filter genuine lexical entity misses while excluding case/spacing-only misses.
Control clips with no covered target remain useful for false insertion evaluation.

## Run and handoff

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\s2-talk-pool\src'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_talk_pool.py --limit 4000
```

Cached-source invocation avoids network:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_talk_pool.py `
  --parquet D:\contextvoice-data\datasets\s2-talk-pool-sources\en-test-0000.parquet `
  --parquet D:\contextvoice-data\datasets\s2-talk-pool-sources\en-validation-0000.parquet `
  --annotations D:\contextvoice-data\datasets\s2-talk-pool-sources\asr_en.tsv.gz `
  --limit 4000
```

Fresh outputs only; completed datasets are immutable and atomically published.
Source-builder default dataset: `D:/contextvoice-data/datasets/s2-talk-pool-v1`.
Default marker: `D:/contextvoice-data/runs/s2-talk-pool/READY.json`.
The marker contains `manifest`, `dataset_root`, source licenses, actual counts,
manifest/context hashes and `asr_quality=unmeasured`. Standard manifest/contexts
can be passed directly to `data_hard_human.py freeze --manifest <manifest>`.
`records.jsonl` retains original annotation timing, literal references,
prior-segment IDs/end times, context hashes and source/output audio hashes.

Offline tests:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/data/test_talk_pool.py -q `
  --basetemp D:\contextvoice-data\tmp\s2-talk-pool-tests-1
```

Tests cover temporal isolation, frozen context before target inspection, literal
case variants, labels/reference drift, speaker partitioning, real build/READY
validation, storage restrictions and overwrite refusal. Fixture audio is
artificial and never included in the delivered real-talk dataset.

## Delivered measurement

First READY published **by 2026-10-13 17:28 Amsterdam**, about 16 minutes after the
brief. `s2-talk-pool-v1`: **2,411** real clips, **1,178 dev / 1,233 test**,
**323 speakers**, **854 whole-speech sources**, **852 term-bearing clips**,
**1,418 target occurrences**, **23,669.38 seconds** of audio.
Dataset footprint **771,141,030 bytes**. This broad initial pool slightly exceeds
the suggested 2,000-candidate aim; no hardness claim is made. Five references
contain one of a small probe list of technology/company names; this is mainly
proper-name/acronym/public-policy speech, not a rich developer-talk corpus.

The first immutable snapshot retains the initial punctuation-inclusive term
extractor. The final importer fixes trailing punctuation in extracted terms and
allows two-letter acronyms; references are unchanged. Rebuild into a fresh version
to use that extractor. First-snapshot contexts are frozen and remain untouched.

An independent accented expansion uses the first `en_accented` shard with
`asr_en_accented.tsv.gz`, excluding IDs already in the first pool:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_talk_pool.py --accented `
  --output D:\contextvoice-data\datasets\s2-talk-pool-accented-v1 `
  --ready D:\contextvoice-data\runs\s2-talk-pool\ACCENTED_READY.json `
  --exclude-manifest D:\contextvoice-data\datasets\s2-talk-pool-v1\manifest.jsonl `
  --limit 2000
```

The same global speaker assignment is used
for both, so combining them preserves whole-speech/source and speaker disjointness.
Reference alignment and genuine raw Whisper entity misses still need the miner's
inspection. **No ASR, model quality or 150-hard-clip result has been measured here.**

**Final miner handoff (17:36):** `READY.json` now points to
`D:/contextvoice-data/datasets/s2-talk-pool-v2/manifest.jsonl`: **2,000 clips**,
**1,000 dev / 1,000 test**, **392 speakers**, **1,176 speech sources**,
**1,032 term-bearing clips**, **1,625 target occurrences**, **20,629.60 seconds**
of audio. Retains every term-bearing clip from both parents plus 968 controls.
No duplicate clip IDs; source/speaker families disjoint across the combined pool.
Contexts are byte-identical copies from their frozen parents. Audio uses ordinary
hard-linked files on D: to avoid duplicating immutable parent audio. Logical final
dataset size **670,877,619 bytes**; actual combined parent datasets **1,296,382,007
bytes** and source cache **4,400,837,836 bytes** (about **5.7 GB** newly stored,
plus small final metadata/context copies). Original pools remain available.

Recreate the final view into a fresh destination:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_talk_pool.py `
  --manifest D:\contextvoice-data\datasets\s2-talk-pool-v1\manifest.jsonl `
  --manifest D:\contextvoice-data\datasets\s2-talk-pool-accented-v1\manifest.jsonl `
  --output D:\contextvoice-data\datasets\s2-talk-pool-v3 --limit 2000
```

Final verification: **6 offline tests passed**, Ruff passed; consolidation checks
duplicates and preserves frozen contexts, and full dataset validation checks audio
headers, manifest/record alignment, context hashes, temporal boundaries, vocabulary
membership and split isolation. No new dependencies or shared-file changes.
