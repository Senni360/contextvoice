# Public evaluation datasets

Sprint 2 also adds `D:/contextvoice-data/datasets/s2-hard-synth`: **96 local Kokoro
TTS clips**, DEV48/TEST48, eight voices, four rate/noise/reverb conditions and
144 target occurrences. These are authored, deliberately target-selected fictional
coding scenarios, not human recordings or production-context evidence. Source and
request families are split; voices are shared. Model assets follow the existing
Kokoro Apache-2.0 attribution. See [SYNTHETIC2.md](SYNTHETIC2.md).

Owner: `data-public`. All downloaded audio, archives, metadata and caches live
under `D:/contextvoice-data/datasets/`; none are committed. Synthetic coding
prompts are documented separately by `data-synth` in `docs/SYNTHETIC.md`.

## Sprint 2: real computing lecture speech (2026-10-13)

The new `s2-tech-human` corpus contains **real human recordings**, independent
of sprint 1 synthetic coding data and AMI. Its initial immutable 20-clip
manifest is `D:/contextvoice-data/datasets/s2-tech-human/manifest.jsonl`;
`D:/contextvoice-data/runs/s2-human-data/READY.json` advertises its path/hash.
The 100-clip expansion uses a separate directory and marker (below), so an
evaluation already using the initial manifest cannot change underneath it.

| Source / split | Primary media and transcript source | License / source download size |
| --- | --- | --- |
| DEV: Ana Bell, MIT 6.0001 Fall 2016, lecture 1 | [What is Computation?](https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/resources/lecture-1-what-is-computation/); publisher WebVTT captions and its linked Internet Archive MP4 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/); 101,137,401-byte MP4, 62,402-byte VTT |
| TEST: Srini Devadas, MIT 6.006 Fall 2011, lecture 1 | [Algorithmic Thinking, Peak Finding](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/lecture-1-algorithmic-thinking-peak-finding/); publisher WebVTT captions and its linked Internet Archive MP4 | CC BY-NC-SA 4.0; 121,291,539-byte MP4, 67,273-byte VTT |

Attribution: MIT OpenCourseWare, Ana Bell and Srini Devadas. No endorsement
implied. Changes: caption whitespace/markup normalization, sentence grouping,
audio excerpting and conversion to mono PCM16 WAV at 16 kHz. Original captions,
source hashes, URLs and `ATTRIBUTION.md` accompany the derived dataset. Source
downloads are under `D:/contextvoice-data/datasets/s2-tech-human-sources/`.

The [MIT terms](https://ocw.mit.edu/pages/privacy-and-terms-of-use/), checked
2026-10-13, explicitly permit AI training subject to attribution,
**noncommercial use and ShareAlike requirements for derivative models**.
Use this corpus for noncommercial research/evaluation. Training workers must
retain attribution and the applicable license; it is not an unrestricted
commercial-training source. TEST is reserved for evaluation, never training.

### Context, targets and independence

Each context uses a paraphrase of the publisher's lecture description plus
complete caption cues from the preceding 180 seconds, ending at or before the
clip start. Current, overlapping and future cues never enter context. The
fixed `TECH_TERMS` vocabulary annotates technical terms; context terms must
already occur literally in the abstract/history. No target list is inserted
into context. References preserve publisher spelling and case. Targets preserve
the exact reference case and use longest non-overlapping phrase matches.
**Targets missing from context remain in the scoring denominator**; the
sidecar labels covered/missing entries. A target entry counts a distinct term
per clip, not every repeated spoken mention.

Splits are assigned by course/lecture and named lecturer before sampling:
Python/Ana Bell is DEV; algorithms/Srini Devadas is TEST. These lectures have
no upstream official train/test labels; this is a derived research split.
Sample selection is deterministic SHA256(source ID, start time) order within
positive/negative pools: 80% technical positives, 20% negative controls per
source. Clips are non-overlapping 4–20-second sentence groups after the first
two minutes. Explicit speaker labels/stage directions are excluded. Named
speaker attribution is session-level, **not guaranteed diarization**: unlabelled
audience speech could remain.

Initial measured artifact checks: **20 clips, DEV10/TEST10, 160.51 seconds,
23 target entries, 14 covered by context, 4 negative clips**. All WAV headers
and evaluator manifest/context loading passed. The published 100-clip expansion
at `D:/contextvoice-data/datasets/s2-tech-human-100/manifest.jsonl`, advertised
by `D:/contextvoice-data/runs/s2-human-data/READY_100.json`, has **DEV50/TEST50,
847.392 seconds, 108 target entries, 82 covered entries and 20 negatives**.
The initial 20 clips are a subset of these 100; do not count them as independent
corpora. Derived directories occupy 5,374,776 and 27,763,748 bytes respectively;
cached source downloads occupy 222,728,970 bytes. All 120 sidecar rows also
passed the prior-end <= clip-start timing check. Audio quality, ASR TermAcc/FA,
WER and latency are **not measured by this data worker**. Publisher captions
are not independently listened/verified and may contain transcription errors;
caption-level clip boundaries may be imprecise. Technical lecture speech is
not a validation of microphone dictation or repository identifier spelling.

### Build and consume

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s2-human-data
$env:PYTHONPATH = "$PWD\src"
$env:CONTEXTVOICE_ENV = 'C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_tech_human.py --download
# Expansion: publish separately; never overwrite the ready 20-clip corpus.
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_tech_human.py `
  --clips-per-source 50 --output D:\contextvoice-data\datasets\s2-tech-human-100 `
  --ready D:\contextvoice-data\runs\s2-human-data\READY_100.json
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/data/test_tech_human.py `
  --basetemp D:\contextvoice-data\tmp\s2-human-data-repro -q
```

Outputs are ordinary evaluator-compatible JSONL manifests and ContextBundle
JSON files. Read `manifest.jsonl` with `contextvoice.eval.manifest.load_manifest`
and filter `split="dev"` or `split="test"`. Python dependencies are already in
the shared venv; `ffmpeg` must be on PATH. No GPU, paid API or new dependency.

## Sprint 2: secondary AMI prior-dialogue diagnostic

Manifest: `D:/contextvoice-data/datasets/s2-tech-secondary/manifest.jsonl`;
marker: `D:/contextvoice-data/runs/s2-tech-data/READY.json`. This is an
**existing-source diagnostic**, distinct from the new MIT lecture corpus.
Attribution: AMI project consortium; Jean Carletta et al., The AMI Meeting Corpus.
The [official corpus](https://groups.inf.ed.ac.uk/ami/corpus/) and
[download/licensing page](https://groups.inf.ed.ac.uk/ami/download/) license
signals/transcription under **CC BY 4.0**. The worker retained official
`LICENCE.txt` with its source note. Audio reuses cached Edinburgh CSTR IHM test
shards 2/3 at revision `46f28f2503e2ec48f8867a84eef356c70476beab`.
The only new download is the
[manual annotations v1.6.2 archive](https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip),
22,887,865 bytes under `D:/contextvoice-data/datasets/_tech_secondary_sources/`.

Worker-measured: **60 unique human clips, 343.5500625 seconds, eight speakers,
eight meetings, DEV30/TEST30, 58 target entries and 12 negative controls**.
DEV uses IS1009a-d; TEST uses TS3003a-d. Source families and speakers are disjoint,
with no speaker/audio overlap against sprint 1 AMI160. Both groups originate
in upstream AMI TEST: the derived DEV assignment does not retain official
benchmark eligibility. TEST must remain excluded from training.

Contexts supply the same fixed 24-term remote-control product-design vocabulary
for every row, plus only completed prior dialogue from that meeting: end at
least 50 ms before the current start, within 60 seconds, at most six turns /
1500 characters. **58/60 rows have nonempty prior dialogue**. No current,
future or overlapping turn enters context. These are publisher-transcribed
past turns, not live ASR context. `user interface`/`interface` overlap on five
rows; 58 target entries are not independent spoken occurrences. Selection
uses vocabulary presence, 2–12-second duration and meeting/speaker round robin.

References use manual word casing only when their lexical sequence agrees with
the mirror transcript. Word midpoints select the interval; punctuation is
omitted, acronym underscores removed (`L_C_D_` → `LCD`), and fixed-vocabulary
casing normalized. All 60 selected references agree lexically; 4853/4854 source
turns aligned, and the unmatched turn was ineligible. Original uppercase mirror
references remain in sidecars. Audio is CPU-converted mono PCM16 16 kHz.
ASR TermAcc/FA, WER and latency are **unmeasured by the data worker**. This is
electronics/product-design meeting speech, not coding dictation. No GPU/LLM
calls or new dependencies; spend $0.

Reproduce after integrating the secondary worker:
`python scripts/data_tech_secondary.py --output D:/contextvoice-data/datasets/<fresh-name>`
with shared Python and the integrated `src` on `PYTHONPATH`. Details retained in
`D:/contextvoice-data/runs/s2-tech-data/DATASET.md`; branch commit `aae32eb`.

## Sprint 1 sources and licenses

| Source | Primary source / license | Why included |
| --- | --- | --- |
| LibriSpeech test-clean | [OpenSLR SLR12](https://www.openslr.org/12/); [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Recorded audiobook speech; WER sanity check. Attribution: Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur, LibriSpeech (2015). |
| AMI IHM test | [AMI corpus](https://groups.inf.ed.ac.uk/ami/corpus/), [official audio/annotation license](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml), CC BY 4.0; [Edinburgh CSTR mirror](https://huggingface.co/datasets/edinburghcstr/ami) | Real technical meeting speech, including remote-control product design. Attribution: AMI project consortium; Jean Carletta et al., The AMI Meeting Corpus. |
| ContextASR-Speech English | [Publisher dataset](https://huggingface.co/datasets/MrSupW/ContextASR-Bench), MIT in dataset card; [publisher code/paper links](https://github.com/MrSupW/ContextASR-Bench) | Actual contextual-ASR benchmark with supplied domain and entity lists. Audio is **publisher-generated TTS**, not human recordings. Attribution: He Wang et al., ContextASR-Bench (2025). |
| HearInContext English test | [Publisher dataset/card](https://huggingface.co/datasets/OPPOer/HearInContext), [Apache-2.0 license](https://huggingface.co/datasets/OPPOer/HearInContext/blob/main/LICENSE) for original contributions; third-party materials retain their licenses | Actual implicit/explicit contextual-ASR benchmark, shared homophone audio and supplied histories. **Synthetic CosyVoice2 audio**; English reference voices from VCTK 0.92, original reference recordings not redistributed. Attribution: Yifan Gao, Yao Tian, Hongbin Suo, OPPO Mente Lab, HearInContext (2026). |

These licenses and dataset descriptions were checked against primary sources
on 2026-10-12. ContextASR-Bench's dataset card declares MIT but contains no
separate data LICENSE file in the inspected repository root; retain the card.
This worker made no licensing assumptions from a code repository alone.

Earnings-21 was investigated but not downloaded: its [official license](https://github.com/revdotcom/speech-datasets/blob/main/earnings21/LICENSE.md)
expressly covers transcripts and associated alignment text, while the paper
discusses public earnings-call audio under fair use. The worker does not relabel
that audio as CC BY-SA. SPGISpeech requires a custom academic agreement; it was
not used for this startup sprint. AMI supplies the clearly licensed real
technical-speech subset instead.

## Artifact contract and reference integrity

Every dataset directory contains `manifest.jsonl`, `contexts/<context_id>.json`,
`audio/*.wav`, `records.jsonl` and `provenance.json`.

Manifests contain exactly the nine architecture fields: `id`, `audio`, `text`,
`spoken`, `context_id`, `target_terms`, `source`, `speaker`, `split`. Audio paths
are relative; WAVs are mono PCM16 at 16 kHz. Source references are preserved
verbatim, including LibriSpeech/AMI uppercase scoring text. `spoken` is empty:
the sources do not supply a separate verified spoken-form annotation. It is
not generated by a model or guessed from the reference. Context terms use the
five agreed fields; unknown spoken forms stay empty.

`records.jsonl` is a **scoring/provenance sidecar**, not model context. It stores
source IDs/annotations, source audio paths and measured duration. New builds
also record source member/file SHA256, output WAV SHA256, conversion elapsed
seconds, and Python/numpy/scipy/soundfile/libsndfile versions per row. Archive
and parquet hashes identify the containing source. A streamed ContextASR TAR
gets a hash and byte count of the **consumed prefix including TAR read-ahead**;
this is explicitly distinguished from a full archive hash. Local TARs get the
full archive hash. Provenance also hashes the completed records sidecar.
`provenance.json` records source URLs, licenses, attribution, selection, source
metadata/archive SHA256 and manifest SHA256. HF release pins used in this run:

| Repository | Revision |
| --- | --- |
| `edinburghcstr/ami` | `46f28f2503e2ec48f8867a84eef356c70476beab` |
| `MrSupW/ContextASR-Bench` | `7906fd98d1d093bf244df80e726e07fc8afed6a6` |
| `OPPOer/HearInContext` | `b5a6a56469675bbb8d3aef4160eb0361402cfce6` |

All sprint 1 public subset rows below use `split="test"`, preserving their
evaluation role. No development split was invented for those subsets. Do not tune on these
subsets and describe the resulting numbers as held-out benchmark scores.

## Context and sampling policies

- **LibriSpeech:** sorted speaker round robin, 240 clips across 40 speakers.
  Empty context and target lists. This is a deterministic small sanity subset,
  not a replacement for the entire official test-clean result.
- **AMI:** search selected IHM test shards in their original order, retain
  2–25-second utterances containing a manually fixed task vocabulary. Vocabulary
  is chosen from the documented remote-control design task, not inferred per
  reference; terms include REMOTE CONTROL, LCD, INFRARED, PROTOTYPE, BATTERY,
  CIRCUIT and MANUFACTURING. Casing follows the mirror's uppercase references.
  Full list: `AMI_TERMS` in `contextvoice.data.public`. This is a **derived jargon
  evaluation**, not an official AMI biasing list. Target terms are exact,
  boundary-aware occurrences in the supplied transcript. Some overlap, e.g.
  REMOTE and REMOTE CONTROL; report the vocabulary when comparing TermAcc.
  Preserve uppercase publisher references. Lowercase output can have WER 0
  and strict TermAcc 0: report a separately labelled **case-insensitive lexical
  term-accuracy companion**, using case folding and whole-term boundaries,
  alongside strict spelling-sensitive TermAcc. The 201 target entries include
  overlapping labels, not 201 independent spoken mentions; 18 rows contain
  both REMOTE and REMOTE CONTROL.
- **ContextASR:** stream the first English speech TAR shard, stop after 120
  matching WAV members; keep the publisher's complete `entity_list` in context,
  and exact reference-present terms as targets. The entity list is an **oracle
  hint**. Its performance is an upper-bound contextual setting, not evidence of
  collecting realistic project context. References are not chunked or aligned
  with invented timestamps. Clips average about 43 seconds. **All 120 IDs are
  BANK-family clips from one shard**, despite 40 varied domain-label strings.
  This is a narrow publisher-TTS oracle subset, not domain-balanced coverage
  or evidence about human coding dictation. No additional shard was downloaded
  during hardening; expansion requires a separately declared selection.
- **HearInContext:** select 20 English `parent_id` groups by deterministic SHA256
  order, keep both interpretations, both voices and C0/C1/U/C3. Forty unique
  waveforms yield 320 annotation records. Preserve provided history verbatim.
  C0/C1/U contexts have **no terms**; branch labels, candidate lists and reference
  text never enter model context. C3 uses a branch term only when that exact
  term already occurs in the publisher's explicit history and reference.
  Generic TermAcc is meaningful only for C3 (66 target occurrences in this
  subset). For implicit homophone recall, score `upstream.branch_word` from
  `records.jsonl` separately; do not put it in context. Conditions reuse the
  same audio: assess paired differences, not independent sample significance.

## APIs and reproduction

`contextvoice.data.public` exports `build_librispeech`, `build_ami`,
`build_contextasr`, `build_hearincontext`, `validate`, and pure `hear_adapter`.
Builders return provenance dictionaries. Imports and metadata adapters do not
require torch, Hugging Face `datasets`, model downloads, GPU or LLM access.

PowerShell, from `C:/Users/senni/contextvoice-wt/data-hardening`:

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/data-hardening/src'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:TEMP = 'D:/contextvoice-data/runs/data-hardening'
$env:TMP = $env:TEMP
$python = 'D:/contextvoice-data/lead-check-venv/Scripts/python.exe'
& $python scripts/data_public_build.py librispeech --limit 240
& $python scripts/data_public_build.py ami --limit 160 --ami-shards 2 --revision 46f28f2503e2ec48f8867a84eef356c70476beab
& $python scripts/data_public_build.py contextasr --limit 120 --revision 7906fd98d1d093bf244df80e726e07fc8afed6a6
& $python scripts/data_public_build.py hearincontext --limit 20 --revision b5a6a56469675bbb8d3aef4160eb0361402cfce6
& $python scripts/data_public_build.py validate --output D:/contextvoice-data/datasets/librispeech-test-clean
& $python -m pytest tests/data_public -q --basetemp D:/contextvoice-data/runs/data-hardening/pytest -p no:cacheprovider
```

Use the shared `D:/contextvoice-data/venv/Scripts/python.exe` once the lead's
initial sync completes. The authorized fallback produced the current artifacts.
Runtime packages: numpy, soundfile, scipy; AMI also uses pyarrow. All are in the
scaffold directly or via `datasets`. Only `pyarrow==26.0.0` was added to the
fallback environment. No shared files or dependency declarations were edited.

`--input` accepts an existing source archive/parquet/JSONL. `--archive` accepts
a ContextASR TAR path or HTTPS URL. `--domain` optionally selects exact upstream
domain labels. `--limit` for HearInContext means parent groups, not records.
`--data-root` relocates downloads; use a fresh root when changing HF revision
because existing cached files are reused. Bounded downloads retry three times,
write temporary files and verify supplied HearInContext audio SHA256 hashes.
TARs are read as streams/bytes; archive paths are never extracted onto disk.
Unsafe paths, Windows path aliases, links/special TAR members and duplicate
archive members are rejected. ContextASR rejects duplicate source paths,
basenames and generated IDs across the full metadata table before filtering
domains; nested TAR paths must match metadata, while publisher-flattened TAR
members may use their globally unique basename. HearInContext keeps full source
paths below `audio/` in new builds, verifies consistent hashes for legitimately
shared sources, and checks generated IDs/destinations before fetching audio.

Builders now **refuse nonempty output directories** before downloading. Choose
a fresh `--output D:/contextvoice-data/datasets/<new-name>` when reproducing an
existing delivery. Each build uses a sibling staging directory and publishes
only after validation; failed builds remove staging and leave no published
dataset. Existing valid datasets are never silently overwritten or migrated.
Remote TAR safety/uniqueness checks cover the consumed prefix; unconsumed
members are neither validated nor included in the delivered subset.

The validator checks exact manifest/context/term keys, values, unique IDs,
nonempty references, relative paths, target membership in context/reference,
and real WAV sample rate/channels/format/subtype/nonzero frame count. JSON input
rejects duplicate keys, NaN/Infinity and overflow such as `1e999`, including
nested metadata/context objects. Targets must be unique; boolean term weights
are rejected. Paths resolving outside the dataset root are rejected. Optional
sidecars are strictly parsed and checked for aligned IDs, exact durations,
valid hashes and recorded output hashes; recorded manifest/sidecar hashes are
verified. Offline tests use generated fixtures and need neither network nor GPU.

## Measured delivery (2026-10-12)

All four manifest directories passed `validate()` against their actual WAVs.

| Directory under datasets/ | Test records | Unique WAVs | Known speakers | Unique audio seconds | Target occurrences |
| --- | ---: | ---: | ---: | ---: | ---: |
| `librispeech-test-clean` | 240 | 240 | 40 | 2148.47525 | 0 |
| `ami-technical-test` | 160 | 160 | 8 | 1084.17994 | 201 |
| `contextasr-english` | 120 | 120 | Not supplied | 5153.38669 | 888 |
| `hearincontext-english` | 320 | 40 | 12 | 123.08 | 66 (explicit C3) |
| Total | 840 | 560 | — | 8509.12188 | 1155 |

The 400 LibriSpeech/AMI WAVs are real recordings; the 160 unique ContextASR/
HearInContext WAVs are publisher-synthesized audio. HearInContext's record-weighted
duration is 984.64 seconds, because each waveform is evaluated under eight
branch/condition combinations. It contains 20 parent groups and four condition
types. AMI uses test shards 0 and 1; additional test shards 2 and 3 are cached
for future expansion, but are not part of this delivered manifest.

Dataset inventory and manifest hashes are saved in
`D:/contextvoice-data/runs/data-public/inventory.json`; durable worker progress
is `D:/contextvoice-data/runs/data-public/progress.md`. Output WAVs/sidecars total
about 274 MB, and source archives/metadata/caches bring this worker's complete
footprint to about 2.0 GB. No models were downloaded.

Original delivery validation: **18 offline tests passed**, including shared ContextBundle
deserialization, uppercase AMI ground-truth preservation, LibriSpeech speaker
sampling, resampling/stereo conversion, archive traversal avoidance, invalid
manifest rejection, and implicit-context leakage checks. Ruff passed for all
owned Python files. Runs used the lead-authorized fallback CPU environment.

## Hardening and retrospective provenance (2026-10-12)

The reproduced ContextASR basename join and HearInContext flattened-path
overwrite bugs are fixed. Existing delivered datasets had no observed mapping
corruption, so their manifests, references, contexts and audio were preserved.
The three independent data regressions pass with xfail disabled; review files
were read and executed without modification or merging their branch.

`scripts/data_public_provenance.py` performs an offline dry run by default.
`--apply` backs up all original sidecars on D: before explicitly updating only
`records.jsonl` and `provenance.json`. It verifies preserved artifact hashes,
cached archive/parquet/metadata hashes, source references/speakers/annotations,
and sample-for-sample source conversion before writing. Reproduce with:

```powershell
& $python scripts/data_public_provenance.py
& $python scripts/data_public_provenance.py --apply
```

The applied update hashed **all 560 output WAVs / 840 rows** and verified
**440 unique source conversions** (240 LibriSpeech + 160 AMI + 40 HearInContext),
with zero PCM mismatches. Source-audio hashes exist for **720 rows / 440 unique
WAVs**. ContextASR metadata matches all 120 original sidecars, but its uncached
streamed TAR and 120 original WAVs cannot be retrospectively hashed or compared;
those source hashes are explicitly `null`. Its retained dataset card is hashed
and the license link now pins the recorded HF revision. HearInContext retains
hashes of its local card and data LICENSE.

Original conversion versions and elapsed times were not captured; retrospective
rows explicitly use `conversion_runtime=null` and `conversion_seconds=null`.
The **verification** runtime is separately recorded: Python 3.12.13, numpy 2.2.6,
scipy 1.18.1, soundfile 0.14.0, libsndfile 1.2.2. Future builds record actual
conversion versions/timing and source/output hashes during conversion.

Report: `D:/contextvoice-data/runs/data-hardening/provenance-applied.json`.
Original sidecar backup:
`D:/contextvoice-data/runs/data-hardening/backup-20261012T154130880709Z/`.
All four manifest hashes and every pre-update audio/context hash stayed equal.
Counts remain **840 records, 560 unique WAVs, 400 real + 160 publisher-TTS WAVs,
1155 target entries, 8509.121875 unique audio seconds**. No sources were downloaded
or optional domains expanded during hardening; spend was $0 and no new packages
were installed.

Hardening validation: **71 owned offline tests passed**; combined with the
read-only independent review tests, **88 passed** with xfail disabled after a
clean rebase onto lead integration `6d9b7c1`. This includes all three data
regressions and the separately owned, integrated eval context-membership fix.
Ruff and whitespace checks passed for owned files. All review tests remained
read-only; their xfail markers are for the lead to remove after merging fixes.

WER, model TermAcc and latency have **not been measured** by this worker. No
model calls, OpenRouter spending or GPU work occurred. No manual full-corpus
audio/transcript audit was performed; ground truth is exactly the publisher's.
# Sprint 2 technical stress cohorts

The latest primary sets are balanced technical110 (DEV55/TEST55,124 targets)
and fresh technical219 (all original TEST,237 targets), plus20 controls and30
formatting clips separately. Markers under D:/contextvoice-data/runs/s2-hard-human:
READY_BALANCED_TECHNICAL.json and READY_FRESH_TECHNICAL.json. Raw Whisper lexical
errors select these sets; they measure conditional recovery, not population ASR.
Balanced is source-disjoint replay with94 previously scored audio clips and four
speaker overlaps. Fresh holds out four new lectures and three lecturers.

MIT OCW uses CC BY-NC-SA4.0 publisher captions; AMI uses CC BY4.0 manual XML;
the31 parliamentary-name cases use CC0 VoxPopuli and stay secondary. Source URLs,
attribution and transformations remain in dataset source records on D:. Screened
captions are not independent listening gold. The withdrawn v004 public-name set
has reference corruption and must not be used.

Native T3 evaluation v7 contains61 distinct authored-user messages (36 target-bearing,
85 labels,25 controls) from18 threads/four projects, rendered with eight synthetic
voices and preassigned clean/rate/noise conditions. It is private synthetic audio,
not a real-human-speech corpus; no cloud upload. Dataset lives under
D:/contextvoice-data/runs/s2-t3/real-messages-synthetic-voices-v7.

