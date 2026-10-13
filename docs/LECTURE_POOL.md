# MIT OCW lecture candidate pool

CPU-only, zero paid calls. `scripts/data_lecture_pool.py` freezes a standalone
standard manifest and contexts **before** the hard-human worker runs ASR.
All eligible non-overlapping 4–20 second complete caption sentence groups are
included, including negative controls; no target quota or easy-clip sampling.
Labelled speakers, stage directions, long sentences and short tails are omitted.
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

First READY (17:14 CEST): **639 clips / 4,940.352 s (82.34 min)**, DEV334/TEST305,
73 rare targets, 62 covered by preceding context, 567 negative clips,
172,004,374 bytes. Expanded pool counts will replace READY when complete.
Four offline tests pass, including full-history/no-current-context and immutable
version reuse. No new dependencies or changes to shared contracts.
