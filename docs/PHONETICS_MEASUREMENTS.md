# Windows phonetics measurements

Worker: `phonetics-real`, branch `w/phonetics-real`. Measured 2026-10-12 on
Windows 11 build 26200, Python 3.12.13. All artifacts are under
`D:\contextvoice-data\runs\phonetics-real`; no paid calls or added dependencies.

## Checkpoint

`scripts/phonetics_download.py` precached
`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, pinned revision
`2c733782da5604684829819a5eb744c193fe9398`, with Hugging Face libraries in the
lead-check environment. Download completed in **136.66 s**, **1,263,542,329 bytes**
including six checkpoint/config/tokenizer files. It imports no torch. State,
sizes and local snapshot path are in `download.json`. The checkpoint is on D:
under `models/phonetics`, and acoustic measurements load the local path with
`local_files_only=True`.

## Real bundled G2P and search scaling

Run `scripts/phonetics_measure_lexicon.py` using the lead-check environment.
The script collects up to 2,000 terms per repository from the ten public clones
on D:, deduplicates written terms, shuffles with seed 42 and keeps 5,000.
`lexicon-terms.json` freezes the exact pool. Only repository context contributes
terms; no utterance references are consulted.

Versions: phonemizer **3.4.0**, espeakng-loader **0.2.4**, NumPy **2.2.6**.
Actual wheel-bundled Windows eSpeak DLL initialization: **655.38 ms** in the
final run (**413.44 ms** in the initial run).
Subsequent 4,999 uncached G2P calls bypass the Python cache: median **0.1094 ms**,
p95 **0.2260 ms**, total **633.79 ms**. Cached pass over all 5,000 terms:
median **0.0002 ms**, p95 **0.0004 ms**, total **1.34 ms**. Distinct written
terms can share spoken forms; bypassing the cache keeps uncached timing honest.

Search builds a lexicon from the primary precomputed IPA. Twenty fixed queries
(seed 43) sample the smallest 100-term set and are reused at every scale.
Whole-span queries are exact G2P; substring queries surround the same IPA with
G2P of “please rename” and “in the provider”. They are controlled phone
queries, **not acoustic recognition accuracy**.

| Terms | Build ms | Whole median / p95 ms | Substring median / p95 ms | Whole top-1 / top-5 | Substring top-1 / top-5 |
|---:|---:|---:|---:|---:|---:|
| 100 | 3.24 | 2.95 / 7.78 | 9.53 / 11.61 | 20/20 / 20/20 | 20/20 / 20/20 |
| 1,000 | 45.96 | 20.18 / 49.19 | 71.38 / 105.23 | 20/20 / 20/20 | 14/20 / 20/20 |
| 5,000 | 286.05 | 97.26 / 215.20 | 286.74 / 352.46 | 19/20 / 20/20 | 0/20 / 6/20 |

An owned runtime optimization removes three transient tuples per substring DP
cell and omits unnecessary whole-span path tracking while preserving tie
ordering. Before/after at 1,000 terms: whole median **36.20 -> 20.18 ms** and
substring **124.79 -> 71.38 ms**. At 5,000 terms: **136.58 -> 97.26 ms** and
**488.32 -> 286.74 ms** respectively. Top-1/top-5 counts are unchanged at every
scale. Independent exhaustive nonempty-span comparisons validate distances
and returned spans. Baseline JSON is retained as `lexicon-measurements-before.json`;
the final figures above are in `lexicon-measurements.json`.

At large lexicon sizes, short exact substrings/homophones crowd out the intended
term in global top-k. Relevance breaks acoustic-distance ties; the current
search does not penalize short incidental matches. Restricting search to ASR
word windows or smaller context sets is appropriate for fusion; these figures
do not establish final transcript TermAcc. Measurements were made during other
sprint activity, not on an idle isolated machine.

## Acoustic pilot runner and diagnostic policy

`scripts/phonetics_pilot.py` defaults to CPU, four torch intra-op threads, one
inter-op thread, local cached weights, and all 30 Kokoro coding-pilot clips.
CUDA is rejected until `runs/asr-gpu/gpu-complete.json` exists. Every engine CUDA
call already acquires the shared GPU lock and frees VRAM before releasing it.

Artifacts in `<device>/phones/<id>.json` contain model-emitted IPA tokens,
CTC frame-run start/end/confidence, duration, model ID/revision, the full model
and inference configuration, encoded-WAV SHA-256, configuration SHA-256, and
explicit audio-load/phonetics stage latencies, with no reference text or target
terms. They are serialized before context matching.
`<device>/matches/` contains matches generated exclusively from acoustic phones
and the existing context JSON; references are then consulted separately under
`<device>/diagnostics/`. A repeated first clip measures warm inference separately
from initial model loading. Audio loading/resampling and lexicon building are
outside acoustic latency. Search latency is measured separately.

Diagnostic PER uses unit-cost token Levenshtein S/D/I divided by the number of
reference phones, with the same IPA segmentation on both sides. Report both
strict normalized IPA and an optional version removing only length marks.
Reference IPA comes from bundled eSpeak on `manifest.spoken`; it is diagnostic
and is **not human-annotated phone truth**, and never enters candidate generation.
Timing checks establish finite, ordered, non-overlapping frame runs within the
audio and valid probabilities, not forced-alignment accuracy. Candidate top-20
target recall is a diagnostic retrieval measure, not final TermAcc or TermFA.

Initial state: the shared CUDA torch environment is still installing; no torch
is installed in the fallback environment, and no fallback torch was added.
Real acoustic quality/latency remain pending that prerequisite. Per the lead's
GPU schedule, ASR runs first, followed by a 10-clip phonetics CUDA smoke.
After successful CUDA completion and model cleanup, the runner writes
`runs/phonetics-real/gpu-complete.json` so heavy baseline GPU batches can start.
It refuses to publish a CUDA handoff after fewer than five clips.

## Reproduce

```powershell
Set-Location C:\Users\senni\contextvoice-wt\phonetics-real
$env:PYTHONPATH = "$PWD\src"
$phoneticsPython = 'D:\contextvoice-data\lead-check-venv\Scripts\python.exe'
& $phoneticsPython scripts/phonetics_download.py
& $phoneticsPython scripts/phonetics_measure_lexicon.py
& $phoneticsPython -m pytest tests/phonetics -q
# Once shared torch is ready; CPU does not require opening the CUDA gate:
$phoneticsPython = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $phoneticsPython scripts/phonetics_pilot.py --device cpu --limit 30
# Once the ASR completion gate exists:
& $phoneticsPython scripts/phonetics_pilot.py --device cuda --limit 10
```

Offline tests: **39 passed, 4.01 s**; Ruff check/format passed. Added meaningful
PER S/D/I, length normalization, timing-sanity, local-only loader/G2P and
exhaustive substring alignment tests. Runtime CTC fixes
discard word delimiters/whitespace and reject nonfinite stride/duration. No
changes to shared contracts, configuration, dependencies or main.
