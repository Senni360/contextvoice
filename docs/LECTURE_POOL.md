# MIT OCW lecture candidate pool

CPU-only, zero paid calls. `scripts/data_lecture_pool.py` freezes a standalone
standard manifest and contexts **before** the hard-human worker runs ASR.
All eligible non-overlapping 4–20 second complete caption sentence groups are
included, including negative controls; no target quota or easy-clip sampling.
Labelled speakers, stage directions, shared license/donation announcer, long
sentences and short tails are omitted.
Labels are never scoring targets. Publisher spelling remains literal.

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\s2-lecture-pool\src'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_lecture_pool.py `
  --output D:/contextvoice-data/datasets/s2-lecture-pool-v1
# Expanded, immutable next version; downloaded media are reused:
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_lecture_pool.py `
  --advanced --download --reuse-pool D:/contextvoice-data/datasets/s2-lecture-pool-v1 `
  --output D:/contextvoice-data/datasets/s2-lecture-pool-v2
```

Discovery marker: `D:/contextvoice-data/runs/s2-lecture-pool/READY.json`, atomically
replaced only after the build validates. Consumers retain the manifest path/hash
they began with. Versions are immutable; IDs remain stable across versions.
The original 100-clip MIT subset overlaps these source sessions: do not count
those recordings twice or treat already examined clips as unseen holdout.

Manifest fields: `id`, relative `audio`, literal `text`, `spoken`, `context_id`,
`target_terms`, `source`, `speaker`, `split`. Context JSON has standard `summary`,
`snippets`, `terms`; context uses a publisher-description paraphrase/title and
**all** complete prior caption cues ending at/before clip start, without a history
window. Speaker labels/stage directions are removed from context history.
Current and future captions never populate context. Source-family vocabulary is
fixed in code; only literal occurrences in abstract/history enter context terms.
Current-reference matching supplies scoring targets only, never context.

`records.jsonl`: time range, family, prior-cue count/end, covered/missing targets,
and literal case profile. Case-only ASR errors are **not measured** here; the miner
must compare predictions and reject those from phonetic-error admissions.
`sources.json`: URLs, fixed vocabulary, lecturer, split/family, byte size, license
and caption limitations. `provenance.json`: actual counts/duration and limitations.
All WAVs are standalone mono 16 kHz PCM16; no source-video dependency at mining.

Sources are MIT OpenCourseWare, under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
and [MIT terms](https://ocw.mit.edu/pages/privacy-and-terms-of-use/), including their
noncommercial/ShareAlike provisions for derived training uses. Attribution and
changes accompany every version. Publisher-provided captions have unverified
manual creation and possible publisher spelling/timing errors; they are not an
independently listened gold set. No dubious YouTube auto-caption substitute.

Whole lectures, families and named lecturers are assigned before extraction:

| Source | Lecturer | Split | Source page |
|---|---|---|---|
| Python 1 (6.0001) | Ana Bell | DEV | [Computation](https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/resources/lecture-1-what-is-computation/) |
| Algorithms 1 (6.006) | Srini Devadas | TEST | [Peak finding](https://ocw.mit.edu/courses/6-006-introduction-to-algorithms-fall-2011/resources/lecture-1-algorithmic-thinking-peak-finding/) |
| Security 8 | James Mickens | DEV | [Web security](https://ocw.mit.edu/courses/6-858-computer-systems-security-fall-2014/resources/lecture-8-web-security-model/) |
| Security 9 | James Mickens | DEV | [Web applications](https://ocw.mit.edu/courses/6-858-computer-systems-security-fall-2014/resources/lecture-9-securing-web-applications/) |
| Security 11 | Adam Chlipala | DEV | [Ur/Web](https://ocw.mit.edu/courses/6-858-computer-systems-security-fall-2014/resources/lecture-11-ur-web/) |
| Security 14 | Nickolai Zeldovich | DEV | [SSL and HTTPS](https://ocw.mit.edu/courses/6-858-computer-systems-security-fall-2014/resources/lecture-14-ssl-and-https/) |
| AI 12A | Patrick H. Winston | TEST | [Neural nets](https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/resources/lecture-12a-neural-nets/) |
| AI 19 | Patrick H. Winston | TEST | [Cognitive architectures](https://ocw.mit.edu/courses/6-034-artificial-intelligence-fall-2010/resources/lecture-19-architectures-gps-soar-subsumption-society-of-mind/) |

Advanced video files total 1,049,372,180 bytes (~1.05 GB); existing two source
videos total 222,428,940 bytes and are reused. New candidate audio/context storage
is measured in READY. ASR hardness and correction gains are not measured here.
Audience identities are not diarized; named-lecturer assignment is session-level.

Video sizes in source-table order: Python **101,137,401 B**, algorithms
**121,291,539 B**, security 8 **192,899,156 B**, security 9 **191,763,740 B**,
security 11 **186,067,634 B**, security 14 **182,918,604 B**, AI 12A
**118,824,673 B**, AI 19 **176,898,373 B**. Exact URL/media/caption associations
are also in each version's `sources.json`.

First READY (17:14 CEST): **639 clips / 4,940.352 s (82.34 min)**, DEV334/TEST305,
73 rare targets, 62 covered by preceding context, 567 negative clips,
172,004,374 bytes in that initial marker.

Final READY (17:32 CEST) points to
`D:/contextvoice-data/datasets/s2-lecture-pool-v3/manifest.jsonl`:

- **3,181 clips / 24,892.853 seconds / 6.915 hours**, eight lectures, six named lecturers.
- **DEV2,278 / TEST903**; whole source, named lecturer and family splits fixed beforehand.
- **1,256 literal target entries; 1,075 context-covered; 952 target-positive clips**.
- **2,229 negative controls; 905,593,920 bytes** including metadata/attribution.
- All newly collected source files and all three retained pool versions total
  **3,035,655,165 bytes (~3.04 GB)**, below the 5 GB worker allocation.
- Manifest SHA256: `8865b44947c339da07743562a46fb33ab5878d2457e782319265f7ad08fea574`.

V3 adds literal API/product/domain scoring annotations from fixed vocabularies,
with context terms drawn solely from the already frozen preceding evidence.
V1/V2 retained the shared MIT announcer in some negative clips; use **V3** for
negative-control evaluation. All target/audio IDs remain stable where retained.
No ASR predictions influenced extraction or any vocabulary/context annotation.
No claim of 150 mined hard errors: finding actual errors is the GPU miner's job.

Fifteen combined offline lecture-pool/existing human-data tests pass, including
full-history/no-current-context, fixed splits, standard evaluator loading, frozen
version reuse, vocabulary reannotation isolation and shared-announcer exclusion.
No new dependencies or changes to shared contracts. GPU use and paid spend: zero.

## Supplemental TEST expansion (source inventory frozen before ASR)

Four new MIT 6.172 Fall 2018 sessions form the new **performance-systems** family,
entirely TEST: lecture 4 (Charles Leiserson), 5 (Tao B. Schardl), 6 (Julian Shun),
13 (Tao B. Schardl). The publisher pages name these lecturers. All are new to
the prior lecture pool; no Python/security DEV teacher or family moves to TEST.
The source definitions and literal assembly/Cilk/API vocabularies are committed
before ASR. Inventory includes technical phrases, products, names, acronyms and
code APIs; ordinary English padding is excluded. Caption spelling stays literal.
Source descriptions are paraphrased from publisher abstracts, without injecting
current targets. Full strictly prior cue context, grouping and controls follow
the existing builder. The original v3 directory and READY.json remain unchanged.

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\s2-lecture-pool\src'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_lecture_pool.py `
  --test-expansion --download `
  --output D:/contextvoice-data/datasets/s2-lecture-test-expansion-v1
```

Separate atomic marker:
`D:/contextvoice-data/runs/s2-lecture-pool/READY_TEST_EXPANSION.json`.
Each video is bounded below 250 MiB. Same MIT CC BY-NC-SA 4.0 license and
noncommercial research attribution apply. ASR hardness remains **not measured**;
this expansion does not establish 150 lexical errors or correction gains.
