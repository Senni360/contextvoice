# Synthetic coding dictation

Worker: `data-synth`, branch `w/data-synth`. All clones, model assets, request caches,
audio, and progress live under `D:/contextvoice-data`. No shared files are changed.

## Running

From this checkout in PowerShell, after the lead's initial shared environment sync:

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/data-synth/src'
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/data_synth_build.py prepare
& $python scripts/data_synth_build.py pilot
& $python scripts/data_synth_build.py build
& $python scripts/data_synth_build.py validate
& $python scripts/data_synth_audit.py D:/contextvoice-data/datasets/synth-coding
& $python -m pytest tests/data_synth -q
```

While the CUDA environment installs, the lead-authorized CPU fallback is
`D:/contextvoice-data/lead-check-venv/Scripts/python.exe`. Use that as `$python`.
`scripts/data_synth_run.py` runs tests, pilot, then full build, auditing each dataset,
with per-stage logs and
timings in `runs/data-synth/`; invoke it using whichever authorized environment is ready.

Pilot: `datasets/synth-coding-pilot/manifest.jsonl` (3 per repo, 30 total).
Full: `datasets/synth-coding/manifest.jsonl` (60 per repo, 600 total).
Both contain `contexts/`, mono 16 kHz PCM16 `audio/`, augmentation `recipes/`,
`build.json`, `provenance.json`, and `validation.json`.
Progress updates after every clip: `runs/data-synth/progress.md`.

The full builder reuses pilot request caches. Re-running the same configuration
skips completed clips. A changed seed, model, commit, backend, or count requires
`--output D:/contextvoice-data/datasets/<new-name>`; this prevents silently mixing runs.
The two datasets share requests and must never be evaluated as independent sets.
Do not launch concurrent builds: a per-dataset lock prevents duplicate writers,
but request caches and the progress file are worker-owned and intended for one run.

After validation, `fingerprints.json` freezes manifest, configuration, provenance,
runtime, every context/recipe/WAV, and `bindings.jsonl`. Bindings explicitly associate
each written/spoken reference and manifest record hash with its context and WAV hash.
Validation/audit/resume refuses changed frozen files. During generation, request caches
already pin each context's SHA256, so rebuilt context cannot silently reuse old requests.

On 2026-10-12 at approximately 17:05 the full corpus restarted once to remove a
voice/augmentation correlation (v1 -> v2). Extraction stayed `standin`; contexts and
cached requests did not change. The obsolete 131-clip partial output is archived at
`runs/data-synth/archives/synth-coding-v1-partial`, outside the dataset discovery tree.
The validated pilot's manifest/audio/context bytes remain unchanged and are stable for ASR.

## APIs and integration

`contextvoice.data.synth.build_dataset(root, dataset, per_repo=60, seed=20261012,
model=..., context_backend="standin", tts=None, request_generator=None) -> dict`
accepts injectable TTS/request adapters for network-free tests.
`validate_dataset(dataset) -> dict` checks target membership, exact written/spoken
agreement, uniqueness, repository-disjoint splits, and physical WAV format.

`synth_context.collect_context(repo, backend="standin")` extracts declarations and
filenames from source while excluding dependencies, fixtures, and test directories.
It preserves exact written forms and generates spoken forms with camel/snake case
splitting, acronym spelling, and spelled file extensions. Sources are repository paths.
`--context-backend context` calls the context worker's `collect(repo=...)` when available.
The explicit backend pins extraction behavior across resumes. No data `__init__.py` is needed.

Manifest and serialized ContextBundle fields match `docs/ARCHITECTURE.md` exactly.
Each target must occur with exact case and identifier boundaries in its written text
and must exist in its context. All other context terms actually present are included.
Spoken references are deterministically verbalized from written requests and context
forms, rather than trusting LLM target lists or spelling.

## Generation and resource use

Requests are produced only by `contextvoice.llm.chat(..., tag="data-synth")`.
Default: `google/gemini-2.5-flash-lite`, temperature 0.85, JSON batches of at most 12,
2400 output tokens. Its [published pricing](https://openrouter.ai/google/gemini-2.5-flash-lite)
was verified on 2026-10-12 ($0.10/M input, $0.40/M output).
The worker reads tag-specific ledger spend and serializes its requests, refusing calls
with less than $0.05 remaining below its $5 cap. Shared `llm.chat` also guards the sprint
budget. The hardened shared client receives `budget_usd=5` on every call and enforces
the per-tag cap with conservative reservations, including unresolved calls. Other
paid model IDs are rejected pending pricing review.
`--model ollama/qwen2.5:3b` is free and runs under `util.gpu_lock()`.
The generation RNG is model-dependent: seeds reproduce audio recipes, while cached
requests reproduce text. Live LLM calls are not guaranteed bit-for-bit deterministic.

Kokoro uses an explicit `CPUExecutionProvider` session, four intra-op threads and one
inter-op thread, keeping GPU available. Eight US/UK female/male voices cycle through
the set. TTS speeds range from 0.94 to 1.06. Four rotating conditions are clean,
Gaussian noise (26–36 dB SNR), light room echoes (18–45 ms), and noise plus room.
Resampling uses scipy polyphase filtering; augmentation has per-clip fixed seeds.
Audio peak is limited to 0.95. Sidecars record settings, duration, generation model,
and actual WAV SHA256. Model/voice bytes and repo commit hashes are recorded.
`runtime.json` records Python, platform, and inference/audio package versions.
Recipe v2 rotates augmentation conditions between voice cycles, so every voice has
all four conditions. The early pilot used v1 (condition tied to voice); it remains a
smoke-test artifact. Completed/partial v1 output preserves its recipe when resumed.

## Repositories, splits, licenses

Dev (420 clips): zod (MIT), vite (MIT), fastapi (MIT), flask (BSD-3-Clause),
express (MIT), requests (Apache-2.0), pydantic (MIT).
Test (180 clips): click (BSD-3-Clause), rich (MIT), pytest (MIT).
Splits are assigned by repository before generation, so a repository never crosses
dev/test. Generic identifiers can naturally recur across projects; this is a
repository holdout, not a lexical holdout.

`runs/data-synth/assets.json` and each dataset's `provenance.json` record upstream URLs,
exact commits, declared licenses, retained upstream license filenames and hashes.
Shallow clones retain the original license files on D:. No source bodies are copied
into dictation text; short context snippets list declaration names and paths.

[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) weights are Apache-2.0;
the [kokoro-onnx wrapper](https://github.com/thewh1teagle/kokoro-onnx) is MIT.
v1.0 ONNX/voice assets come from the upstream `model-files-v1.0` GitHub release.
The original model card is retained beside the downloads, including training-data
attributions. Keep upstream notices/model card with any redistributed artifacts.
This is synthetic research audio, not a benchmark for human speech quality.

## Measurement status

The early pilot completed on 2026-10-12 in 172.266 seconds using the authorized CPU
fallback environment. It has 30 utterances, 161.323 seconds of audio, eight voices,
21 dev / 9 test clips, 49 target occurrences, and 46 distinct target strings.
All 30 WAV hashes and physical audio checks passed. Audio occupies 5,163,666 bytes.
The offline suite currently has 22 passing tests, including interrupted TTS recovery
and coverage of all four conditions for each voice.
The full v2 corpus completed and was audited on 2026-10-12 at approximately 17:38:
600 utterances (420 dev / 180 test), 60 per repository, 2936.951 seconds of audio
(48.95 minutes), and 94,008,826 WAV bytes. Each of eight voices has 75 clips and
every voice has all four conditions; each condition has 150 clips globally.
It contains 985 target occurrences and 543 distinct target strings. There are no
identical written requests shared across dev/test. All 600 WAV hashes, physical
audio checks, exact target/context checks, and frozen corpus bindings passed.
Total tag spend including reservations/settlements was $0.0547016 (cap $5).

Generation used `standin` throughout, with main base `da50a07` and the v2 audio
generator from commit `4685eb1`; later commits add auditing and immutable bindings.
All outputs remain on D:, and only worker-owned code/docs/tests changed.
No project dependency changes are required: the scaffold already includes Kokoro,
soundfile, numpy, and scipy through librosa. The authorized fallback environment
received kokoro-onnx 0.6.1, onnxruntime 1.31.0, flatbuffers 25.12.19, and protobuf
7.36.2. No torch or shared CUDA environment changes were made by this worker.

Runtime counts/durations are written to each dataset's `validation.json` and the
durable progress file. ASR accuracy and human speech realism are not measured by
this builder. The fallback collector uses regex declarations, not a language parser.
TTS acronym pronunciations are specified in spoken references but need listening
review before drawing conclusions about real dictated coding requests.

`data_synth_audit.py` checks every WAV for finite/non-silent samples, verifies hashes
and duration sidecars, and records condition, repository, and target coverage in
`audit.json`. It should be run after a completed build.
