# Sprint 2 harder synthetic dictation

Owned by `w/s2-hard-synth`. Dataset: `D:/contextvoice-data/datasets/s2-hard-synth`.
Builder: `src/contextvoice/data/hard_synth.py`; CLI: `scripts/data_hard_synth.py`.
No LLM calls, paid TTS, downloads, GPU sessions, or dependency changes.

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/s2-hard-synth/src'
$env:CONTEXTVOICE_ENV='C:/Users/senni/contextvoice/.env'
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/data_hard_synth.py plan
& $python scripts/data_hard_synth.py build
& $python scripts/data_hard_synth.py validate
& $python -m pytest tests/data/test_hard_synth.py -q --basetemp D:/contextvoice-data/tmp/s2-hard-synth-YOUR-UNIQUE-RUN
```

The CLI creates exactly 96 unique requests: 48 DEV and 48 TEST, with 72 positives
and 24 ordinary-word negatives. Written references retain the spoken fillers,
hesitation, restarts and self-correction words; identifier spelling is the only
written/spoken normalization. WER therefore scores verbatim dictation, not edited
prose or interpreted self-correction. All positives contain two target terms.

Six fictional project inventories are authored independently of existing pilot,
full-corpus and controls requests. DEV covers tracing, offline documents and job
queues; TEST covers invoices, media and calendars. Project identities and all
16 request-template families per split are disjoint before voice and distortion
assignment. Three sources use each split's families: aggregate by source/family
when comparing systems, rather than treating all requests as independent samples.
Shared language and eight Kokoro voices mean this is neither a lexical nor speaker
holdout. Fresh synthetic sources do not establish unseen human-speech accuracy.

Each source has a fixed 16-term context: 12 project terms and four shared distractors
(`Claude`, `Rich`, `useState`, `Clause`). All 16 terms retain equal weights and the
same snippets for every positive and negative clip. Nothing selects terms from a
clip's reference at evaluation time. Nevertheless these are **deliberately
target-selected, authored synthetic scenarios**, not independently collected live
or production context. References were written to use the invented inventories;
the four distractors deliberately challenge ordinary `cloud`, `rich`, `use state`
and `clause`. READY metadata retains this label. Fixed contexts permit TermFA
measurement on negatives; empty context would hide those false insertions.

The harder recipe uses TTS rates 0.78–1.32, colored synthetic room noise at 10–18 dB
whole-clip SNR, and multi-tap decaying reverberation with a 120–280 ms decay constant,
25–45% wet mix and a three-decay tail. These are simulated distortions, not recordings
of rooms or microphones. Four conditions (`rate`, `noise`, `reverb`, `noise-reverb`)
have 24 clips each. `rate` has no added noise/reverb but still changes speaking rate.
Every voice receives every condition in each split; negative clips use every voice
and condition in each split. Seeds reproduce transformations. Audio is mono 16 kHz
PCM16, capped at 0.95 peak, and includes the reverberation tail.

Existing `D:/contextvoice-data/models/kokoro/kokoro-v1.0.onnx` and `voices-v1.0.bin`
are opened read-only by an explicit CPUExecutionProvider session with two threads.
The retained model card remains beside the assets. [Kokoro weights](https://huggingface.co/hexgrad/Kokoro-82M)
are Apache-2.0; the existing kokoro-onnx wrapper is MIT. Prompts and inventories are
new project-authored text. Keep upstream notices for redistribution.

`manifest.jsonl` and `contexts/*.json` use the existing strict evaluation contracts;
extra family, category and recipe fields live outside the manifest in `definition.json`
and `recipes/*.json`. Manifest `source` describes synthetic origin; use `context_id`
or the request `source_id` for the six source clusters. `build.json` pins definitions,
seed and existing asset hashes. The builder resumes verified completed clips and
refuses changed build configurations, contexts or completed WAVs. It publishes the
partial manifest after each clip. `READY.json` stays false on interruption and becomes
true only after all 96 physical WAVs, references, contexts, durations and hashes pass.
Progress and a small summary go to `D:/contextvoice-data/runs/s2-hard-synth`.

## Measured results

Focused offline tests: **15 passed in 66.81 s** using the shared venv and a unique
D: pytest temporary directory. Scoped Ruff checks pass.

Completed 2026-10-13 at approximately 16:27 CEST. **READY.json is true:** all 96 WAVs
passed physical format/sample, hash, context and reference validation. The corpus
contains **582.210 seconds (9.70 minutes)** of audio in **18,634,930 WAV bytes**, with
144 target occurrences and 72 distinct targets. Each of eight voices has 12 clips;
each of four conditions has 24 clips; every voice/condition pair has three clips.
The recorded provider is **CPUExecutionProvider** and total spend is **$0**.

The final resumed build took **333.521 s**, generating 69 clips and reusing 27 verified
clips from the initial segment. This is resumed-run wall time, not total corpus
generation time. The initial segment was stopped to load a correction for the
jittered final reverb tap exceeding the retained tail; completed clips were preserved.
No ASR inference was run. Small generation evidence is in
`D:/contextvoice-data/runs/s2-hard-synth/summary.json`; the consumer readiness marker is
`D:/contextvoice-data/datasets/s2-hard-synth/READY.json`.

Case/punctuation-normalized written and spoken request comparisons found **zero
exact overlaps** against the existing pilot (30 rows), full synthesis (600 rows)
and controls (250 rows). This checks request duplication, not semantic independence.
Small evidence: `D:/contextvoice-data/runs/s2-hard-synth/request_overlap.json`.
ASR TermAcc, TermFA, WER, latency and human-speech realism are **unmeasured** by this
builder. Consumers should tune on DEV
and freeze their settings before evaluating TEST; publishing TEST prompt definitions
does not make the set a blind benchmark.
