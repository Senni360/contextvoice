# Reproducible baseline harness

Owned entry point: `scripts/baselines_run.py`; implementation: `scripts/baselines_harness.py`.
Real CPU experiments began on 2026-10-12; durable progress and per-row artifacts
are in `D:/contextvoice-data/runs/baselines-real/`. Spend cap is **$0**.
Completed paired heldout171 results, measured cache-off GPU latency and limitations
are in [BASELINES_PAIRED_CODING.md](results/BASELINES_PAIRED_CODING.md).
Plan/validation and injected fake tests work before component merges; real `run` needs
the merged `contextvoice.eval`, ASR, and any selected downstream components in this checkout.
Never add a component worktree to `PYTHONPATH`. Rebase the committed branch onto main first.

## Commands (PowerShell, from the baselines worktree)

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONPYCACHEPREFIX = 'D:\contextvoice-data\cache\baselines-pycache'
$python = 'D:\contextvoice-data\lead-check-venv\Scripts\python.exe'
New-Item -ItemType Directory -Force D:\contextvoice-data\runs\baselines | Out-Null
& $python -m pytest tests/baselines -q --basetemp D:\contextvoice-data\runs\baselines\pytest-local -o cache_dir=D:\contextvoice-data\runs\baselines\pytest-cache
& $python scripts/baselines_run.py validate --manifest D:\contextvoice-data\datasets\synth-coding-pilot\manifest.jsonl --limit 10 --seed 42
& $python scripts/baselines_run.py plan --manifest D:\contextvoice-data\datasets\synth-coding-pilot\manifest.jsonl --split test --limit 10 --seed 42 --engine whisper --variant plain --variant hints --variant aliases --variant fusion --output D:\contextvoice-data\runs\baselines\pilot-plan
```

After the lead schedules actual runs following ASR smoke, use the shared environment:

```powershell
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
& $python scripts/baselines_run.py run --manifest D:\contextvoice-data\datasets\synth-coding-pilot\manifest.jsonl --split test --limit 10 --seed 42 --engine whisper --device cuda --variant plain --variant hints --variant aliases --variant fusion --output D:\contextvoice-data\runs\baselines\pilot-whisper
```

Output directories must be new; the CLI refuses overwrite. Cache defaults to
`D:/contextvoice-data/cache/baselines`. All CLI cache/output locations must be on D:.
Exit status: 0 complete/validated; 1 completed with utterance errors; 2 invalid config,
manifest, missing required eval import, or preflight failure. Interrupts propagate.
Each completed utterance is flushed to JSONL, and `report.json` is checkpointed after
each dataset/variant. An interrupted run is marked interrupted and retains its partial logs.
If a Windows owner-transport shutdown bypasses Python cleanup, record the stop
explicitly in the report with normal-boundary evidence and completed row counts.
The final RAM-pressure stop is recorded in `native-drain-final.json`: both owner
PIDs exited after session cleanup, releasing retained CPU model memory as well as
GPU ownership. Its public Whisper cohort contains only32 LibriSpeech acoustic rows.

## Ablations and interpretation

| Variant | Input stages | ASR context |
| --- | --- | --- |
| `plain` | Whisper or Parakeet | Always `None` |
| `hints` | Whisper with project hints | ContextBundle; Parakeet rejected |
| `aliases` | base ASR → fusion's deterministic unique spoken aliases (`fuse_no_phones`) | Off by default |
| `fusion` | base ASR + phone recognizer → phonetic fusion | Off by default |
| `acoustics` | unhinted ASR + independently recognized phones; retain ASR hypothesis | Always `None` |
| `decoder_trie_plain` | separate OpenAI Whisper backend, zero trie strength | Always `None` |
| `decoder_trie` | same OpenAI Whisper backend + contextual prefix trie | ContextBundle |
| `decoder_nbest` | base ASR → NBestRescorer | Disabled under current authorization |
| `decoder_spans` | base ASR + phones → fusion → ConstrainedSpanDecoder | Disabled under current authorization |
| `resolver` | base ASR + phones → fusion → resolver | Disabled under current authorization |

`--downstream-hints` turns on Whisper ASR context before aliases/fusion; it is explicit
and recorded, enabling both isolated and cumulative ablations. Any requested hints on
Parakeet are rejected before inference; Parakeet cannot be credited with context biasing.
Plans record unsupported variants with reasons; runs skip unsupported Parakeet/trie
combinations. Requested LLM variants abort the entire run before loading models.
The LLM stage adapters are prepared, but there is **no CLI switch to bypass this block**.
The lead must authorize a new task to enable/configure them, including local Ollama.
Default future LLM adapter model is `ollama/qwen2.5:3b`; cloud spend remains unavailable.

The trie decoder uses OpenAI Whisper, unlike the faster-whisper baseline. Compare
`decoder_trie` against `decoder_trie_plain` with the same `--trie-model` and settings,
not against a different model/backend. Its optional dependency is `openai-whisper`
(not installed by this worker). Faster-whisper and Parakeet advertise no genuine n-best;
NBestRescorer may return `no_alternatives`, which must not be claimed as an LLM experiment.
Future decoder statuses/decisions are retained in the per-utterance records.

Constructor options can be passed as JSON through `--asr-options`, `--phone-options`,
and `--fusion-options`. Only named configuration fields are accepted; callbacks,
labels, output directories and backend factories cannot be injected through the CLI.
`--model`, `--phone-model`, `--trie-model`, `--compute-type`, `--beam-size`, and
`--trie-strength` are explicit. Defaults are large-v3-turbo / Parakeet TDT 0.6B v3,
wav2vec2 espeak, and tiny.en respectively; device defaults to CPU.

## Dataset bounds and truth separation

Repeat `--manifest` for multiple datasets; `--dataset` filters exact parent directory
names. `--limit` bounds utterances **per dataset**, `--split` filters exact split values,
`--repo` filters exact `context_id` values, and `--per-repo` adds a cap per context.
The manifest schema has no separate repository field; public context IDs may identify
conversations or bias conditions rather than source repositories.

The full manifest, audio existence, safe paths and all contexts are validated before
selection. Once available, the canonical eval loader additionally validates the manifest.
Selection sorts `sha256([seed, id])` and is independent of manifest order. Plans and runs
record selected IDs, manifest/selection checksums, full and selected counts and filters.
Repeated manifests with duplicate parent names are rejected to prevent log collisions.
For paired HearInContext conditions, the simple context cap does not guarantee group
balanced sampling; schedule explicit condition subsets when making condition comparisons.

`Record` contains scoring truth and never crosses a stage boundary. Stages receive only
audio arrays, fresh ContextBundle copies, Transcript, PhoneSeq or RichTranscript. Cache
keys/payloads never include reference text, spoken references or target_terms. Context
JSON allows only summary/snippets/terms and rejects extra scoring fields. Sources must
still construct context independently of labels; schema validation cannot establish how
valid context strings were generated. Ground truth appears only in output scoring logs.

Primary WER uses **written** references. Spoken WER is separately micro-aggregated on
rows with a `spoken` reference, with explicit coverage and denominator. Identifier
restoration can move these two scores in opposite directions. TermAcc and TermFA use
canonical `contextvoice.eval.metrics.score_text`; all successes/failures are passed to
`contextvoice.eval.runner.aggregate_results`, preserving coverage and failed-target
denominators. There is no competing fallback implementation of production metrics.

## Cache and latency

Content-addressed JSON stores complete base Transcript (word timings/confidences and
actual n-best, if provided) and PhoneSeq (phone timings/confidences). Keys include audio
bytes checksum, 16k mono conversion contract, model/device/options/seed, relevant local
component source checksums and ASR hint context when used. Phones never consume context.
Unhinted ASR intermediates are shared between plain/aliases/fusion and independently of
reference labels. Envelopes verify their key inputs and payload checksum; corruption is
an utterance error, not a silent miss. Writes replace files atomically.

Modes: `readwrite` (default), `readonly` (miss is an error), `off` (fresh/no persistence),
`refresh` (fresh/replace intermediates). **Use `--cache-mode off` for real latency runs**,
then use cached intermediates for cheaper quality ablations. Cached engine `latency_ms`
is preserved as historical model output, never interpreted as fresh inference time.

Dependency versions are also part of the stage identities, so library updates invalidate
old intermediates. Run metadata fingerprints every participating component source tree.

Each stage reports current wall time, cache hit/miss, fresh observed stage wall time or
historical stage wall time, and historical creation timestamp. Fresh stage wall includes
engine-owned lock waits, cold loading and cleanup. Fresh end-to-end latency/RTF is
reported only for successful rows with **zero cached stages**, from audio preparation
through final hypothesis (excluding scoring). It includes harness/checksum and optional
cache-write overhead. Pipeline wall for cached/mixed rows is reported separately.
Historical cache timings are never added to current pipeline time or advertised as E2E.
Do not treat cold-load-inclusive timing as warm streaming inference latency.

The eval aggregator's generic `total`/`pipeline` E2E fields are intentionally unmeasured;
use `fresh_end_to_end_ms` and its coverage instead. Per-stage fresh, cached historical,
current wall, and downstream-only timings each have separate summaries. Fresh RTF uses
sum(latency seconds)/sum(audio duration seconds), not an unweighted per-row mean.

Run metadata includes seeds, constructor config, Python/environment/dependency versions,
GPU name/UUID/driver/VRAM inventory when available, requested model/device, git revision
and dirty state, selection/cache settings and counts. Engine-owned GPU locks apply;
the harness does not nest a separate lock around model calls. Seeded selection does not
guarantee bitwise GPU determinism or identical lock waits.

## Dataset readiness and integration dependencies

Progress sources (read by this worker): `D:/contextvoice-data/runs/data-public/progress.md`
and `D:/contextvoice-data/runs/data-synth/progress.md`.

Public delivered paths: `librispeech-test-clean`, `contextasr-english`,
`hearincontext-english`, `ami-technical-test` under `D:/contextvoice-data/datasets/`.
Synthetic paths: `synth-coding-pilot` (30 requested) and `synth-coding` (600 requested).
Use their actual manifest counts when ready; progress may describe an unfinished build.

No new dependencies or shared-file changes requested. The fallback environment is
sufficient for fake tests and validation. Production audio loading/scoring needs merged
eval and its soundfile dependency; model stages need the shared environment to finish
installation. CPU measurements now use the lead-authorized fallback with two threads.

Readiness validation at 2026-10-12 17:03 Europe/Amsterdam passed for all six manifest
snapshots: LibriSpeech 240, ContextASR 120, HearInContext 320, AMI 21, synthetic pilot 30,
and the in-progress full synthetic manifest 101. This checked entire manifests, asset
existence and context schemas with the merged eval validator; it did not decode every
audio file or perform ASR. Evidence with manifest hashes and seeded selected IDs:
`D:/contextvoice-data/runs/baselines/validation-wave1/validate.json`.

The merged canonical evaluator is covered by a fake-stage integration test, including
failure coverage, failed-target denominator, written/spoken WER and cache latency exclusion.
Future NBest/span/resolver composition is exercised only with fake injected stages; the
production LLM policy block remains in place. At that validation-only checkpoint no
transcription quality or GPU performance numbers had been measured. Current real
measurements are in `docs/results/BASELINES_REAL.md`.

## Real measurement campaign

`scripts/baselines_freeze.py --source <dataset-dir> --output <new-D-directory>`
copies a manifest read once, referenced contexts and provenance sidecars;
it hardlinks immutable published WAVs and records SHA256 for every asset plus
the manifest and UTC freeze time. Growing source manifests are never rewritten.
Repeat `--source` for multiple datasets. Frozen directories retain dataset names.
Wave 1 froze pilot 30 (21 dev / 9 test), growing full synth 249 (all dev),
LibriSpeech 240, AMI 160, ContextASR 120 and HearInContext 320 at 17:16–17:17 CEST.
The full synth snapshot is incomplete and is not a full held-out evaluation.

Pilot CPU commands use `--split dev` and `--split test` separately, seed 42,
large-v3-turbo, int8, beam 5, local-files-only, `--cpu-threads 2` and OMP/MKL/
OpenBLAS thread limits, plain/hints/aliases. Fresh cache misses include actual
ASR inference and cache-write overhead in E2E; aliases reusing plain ASR are
quality measurements without fresh E2E coverage. Use `--cache-mode off` on
separate subsets for independent complete pipeline latency. All pilot rows,
including rows labeled test, are development/smoke because generated requests
overlap the full corpus. Preserve labels but never claim pilot test is held out.
Freeze full held-out selection, excluding pilot request overlap, and fix settings
from development before evaluating it. Public test is never used for tuning.

GPU runs require both `runs/asr-gpu/gpu-complete.json` and
`runs/phonetics-real/gpu-complete.json`; the CLI checks before inference.
No torch fallback or environment sync is performed.
The runner yields outside the GPU lock whenever the performance worker's
`gpu-authorized.json` exists and `gpu-complete.json` does not. It checks before
CUDA seeding and before every bounded batch, retaining that pause across all
performance configurations. `coordination_pause_ms` is separate from session
startup and row latency. Readonly replay does not seed CUDA or open model
sessions, even when its recorded acoustic cache identity uses `device=cuda`.
An explicit `runs/baselines-real/gpu-pause-requested.json` also pauses at each
normal boundary until removed. Fresh CUDA runs have boundaries at most 16 rows
apart, including ordinary calls without a warm session. Resident extensions
require `resident_extension_complete=true` in the performance completion marker.
The initial running cohort lacked this hook: its owner reserved a normal unlock
with `baselines_pause.py`, then interrupted its process transport only after the
same GPU OS lock had been acquired, preserving completed rows/cache artifacts.
`--warm-batch-size 1..16` enters bounded `engine.session()` batches. The engine
owns `util.gpu_lock`; phone inference keeps its own reentrant guard. Startup
and lock wait plus total batch wall including cleanup are recorded in
`session_batches`. Row E2E explicitly excludes session startup/cleanup and
metadata labels this `warm_session`; it must not be represented as cold
application latency. Zero (default) uses ordinary calls including engine cold
load/cleanup where applicable. Cache replay still has zero fresh E2E coverage.

Every successful acoustic stage also writes complete `base_transcript` into
its row log (selected hypothesis, word timings/confidences and real n-best if
provided) before downstream transformations. Decoder round 2 can use this
without reconstructing a downstream hypothesis or accessing scoring truth.
`scripts/baselines_progress.py` refreshes `runs/baselines-real/progress.md`
from flushed partial logs, including actual counts, quality, latency coverage
and $0 cost. These rows are measurements of supplied audio, not offline fakes.

Full synth completed at 17:38 CEST and was frozen under `freeze-wave2-full/`:
600 rows (420 dev / 180 test), manifest SHA256
`20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d`.
`scripts/baselines_holdout.py` derives `holdout-wave2/synth-coding/`, excluding
any full test request matching either written or spoken requests in ALL pilot
rows after conservative punctuation/case normalization. It retained **171 test
rows**, excluded **9 overlaps**, preserved labels, and wrote IDs/hashes/policy.
No held-out inference is allowed before saving fixed development settings.

Four controls manifests (none/unrelated/project/homophones; 250 clips each,
shared paired audio) are frozen separately under `freeze-controls/`. Their
scoring-only metadata sidecars are copied for paired analysis; models receive
only the selected audio and declared context, never category/branch labels.

`--phone-backend onnx --phone-model <local-pinned-model-dir> --phone-options
'{"threads":2}'` selects the merged optional `OnnxPhonemeEngine` CPU adapter.
It is CPU-only and has distinct backend/dependency/source cache identities from
the default torch phone recognizer. It requires no torch installation in the
fallback. Do not import a component worker's checkout to obtain this adapter;
wait for its main merge and rebase. Treat ONNX export parity as a separate
limitation, never label those measurements as torch/CUDA phonetic inference.

`--external-phone-cache <producer-JSONL> --phone-backend onnx --phone-model
iwillsolvehardestproblem/wav2vec2-xlsr-53-espeak-cv-ft-onnx` replays the published
acoustic-only cache, without importing a component worktree. The CLI snapshots
the source under run `artifacts/`, verifies its model ID/schema and joins solely
by encoded-WAV SHA256. Model/revision/weights/config hashes and the producer's
actual device/thread settings are retained. Phone timing is historical; all
such rows have zero fresh E2E coverage. `--cache-mode off` rejects this option.
CPU fusion quality was measured this way on all 30 pilot rows for both ASR
engines, with no additional final hypotheses or TermAcc gain over aliases at
default thresholds. This does not establish torch/ONNX runtime parity.

GPU trie research remains blocked pending explicit later-lane authorization,
even after the two baseline GPU flags exist. CPU tiny research is permitted.

## Pinned acoustic handoffs

`acoustics` is a recording producer, not a fusion method. It passes `None` to
ASR and only audio to the phone recognizer even with `--downstream-hints`.
`baselines_acoustic_ready.py --report <report.json> --output <ready.json>
--expected-identity <protocol.json>` validates complete unique IDs, encoded WAV
hashes, cache keys/payloads, unhinted inputs and exact producer implementations.
The resulting marker lists manifest/source paths, stage cache paths, identities
and completed IDs. Confidence is the shared `prob` field. Category labels are
used only in the completed handoff, never by either acoustic stage.

`--pinned-producer-source <ZIP> --producer-protocol <JSON>` selects an explicit
archive of this worker's native acoustic source. It independently reconstructs
both source fingerprints, verifies the source archive and shared contracts,
and requires identical model/settings/dependency fields before loading anything.
The private module namespace leaves this worktree's `PYTHONPATH`, current fusion
policy and evaluator intact. Reports distinguish actual acoustic producer hashes
from current consumer hashes. Default runs continue to invalidate caches after
source changes; a pinned run actually executes the declared original code.
Decoder variants cannot use this native-source pin. Aliases/fusion use the current
guard implementation with the pinned acoustic recordings.

`--settings-freeze <published-DEV-JSON>` requires matching effective fusion
settings and snapshots the numeric policy/hash before measurement. Full171 TEST
uses the separate coding DEV64 freeze and repository-vocabulary release. Its
ID/request/audio exclusion audit is in `full-heldout-eligibility.json`; test
contexts are fixed from the original full600 freeze, not tuned on TEST output.

GPU coordination also honors an active authorized warm-HTTP episode until its
completion marker. A valid timezone-aware `expires_at` automatically releases
an abandoned grant/pause; malformed expiry remains paused. This is checked
outside native inference, never while holding an engine session.

Controls TEST69 was produced after the DEV-v3 release freeze with the same ASR
and phone StageCache identities as DEV56. ASR identity SHA256 is
`86658bdf06375e2f73ad92008db0daab75fa073d89cb68c3451f1aa9432c0554`;
phone identity is `bb78a9e3b8416303d6f9d5baf6c2d9639ebb31a36b180704e34a14c0dd0dd1d4`.
`controls-test-producer-protocol.json` records the pin and policy hash. Producer
cleanup changes on main are deferred until the acoustic cohort is finished;
fusion/guard evaluation must use a rebased consumer, preserving this provenance.
Controls TEST is an exposure-disclosed diagnostic: earlier small TEST aggregates
were already visible. It is separate from the overlap-excluded coding171 holdout.

`baselines_devcohort.py` freezes full-coding DEV64 after excluding normalized
written OR spoken overlap with any of the 30 pilot smoke rows. Its seeded
round-robin buckets cover every repository and voice; the selection contains no
TEST rows and does not select by recognition errors. The saved cohort policy
records IDs, distributions, excluded overlaps and source manifest checksums.
