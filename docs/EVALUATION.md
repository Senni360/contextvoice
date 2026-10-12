# Evaluation API and reproducible offline check

The evaluator lives entirely in `contextvoice.eval`. It does not import an engine,
make model calls, download data, or choose a model. Reports default to
`D:\contextvoice-data\runs\eval\<unique-run>\report.json` and `report.md`.
Report schema version is **1**. JSON retains hypotheses, references, counts, timings,
manifest SHA256, and every per-utterance error.

## API

```python
from contextvoice.eval import load_manifest, evaluate, PipelineOutput, write_report

dataset = load_manifest("D:/contextvoice-data/datasets/example/manifest.jsonl",
                        split="test", limit=100)

# Any synchronous callable accepting (audio, context); adapt other signatures with
# a lambda. Audio is mono float32 16 kHz; context is ContextBundle or None.
report = evaluate(dataset, lambda audio, ctx: engine.transcribe(audio, ctx),
                  name="whisper-context", gpu=True)
json_path, markdown_path = write_report(report)
```

`evaluate` (also named `run_evaluation`) accepts a `Dataset` or manifest path.
Output may be `str`, shared `Transcript`, shared `RichTranscript` (scored through
`.plain()`), or `PipelineOutput(transcript, {"asr": ms, "fusion": ms})`.
The wrapper's stage durations must be finite, nonnegative numbers. Do not invent
timings for stages that were not measured. `Transcript.latency_ms` is not inferred:
its shared default zero cannot establish that a stage was measured.

`input_mode="utterance"` calls `(PipelineInput, context)` instead. The frozen,
slotted request contains only `id`, `audio_path`, `context_id`, `source`, `speaker`,
and `split`. It contains no reference, spoken reference, targets, root, or context
path. Adapters previously reading `utterance.text` must use their inference output;
the scripted fixture uses only request ID. Default audio mode is unchanged.
Audio still loads to establish duration. Python callbacks are not sandboxed; a
deliberately malicious callable can still read external files.
`audio_loader=callable` permits an already tested alternate loader returning
`(audio, duration_seconds)`; the duration must be positive and finite. This enables
dependency-free runner tests while the shared environment is installing.

`gpu=True` / CLI `--gpu-lock` uses shared `util.gpu_lock` around each pipeline call,
records lock wait separately, and excludes wait from pipeline latency. Pipelines
that manage the GPU lock themselves can leave this off. Engine construction or
other GPU work outside a pipeline call must acquire the shared lock itself.
No GPU or paid inference is needed by the evaluator or its tests.

## Strict dataset validation and safe paths

Manifest JSONL requires `id`, `audio`, `text`, `target_terms`. Optional fields are
`context_id`, `spoken`, `source`, `speaker`, `split`, and `duration_s`. Unknown fields,
duplicate keys/IDs/target terms, wrong types, nonfinite or negative durations,
blank rows, and an empty dataset are rejected. A UTF-8 BOM is accepted. `text` may
be empty; every target must appear literally in it at the defined term boundaries.
Absent/null `context_id` means no context. Other optional strings cannot be null.

All rows are validated before split/limit filtering, so a hidden unsafe row cannot
be skipped. No selected rows is an error. Relative audio resolves from the manifest
directory; contexts resolve as `contexts/<context_id>.json`. Context IDs are safe
filename stems. Absolute paths, drive-relative paths, UNC/rooted paths, parent
traversal, empty/dot components, alternate data streams, Windows device names,
invalid characters, and ambiguous trailing dots/spaces are rejected. Existing
symlinks/junctions must resolve inside the dataset. Paths are resolved again when
used. Dataset directories must not be modified concurrently during a run.

Context JSON accepts only shared `ContextBundle` fields (`terms`, `snippets`,
`summary`), and terms accept only shared `Term` fields (`text`, `spoken_forms`,
`weight`, `kind`, `source`, `ipa`). Defaults follow the shared contracts. Missing
files, unreadable/corrupt audio, malformed contexts, invalid pipeline output, and
pipeline exceptions become explicit error rows; inference continues on later rows.
Manifest structure errors abort before inference. KeyboardInterrupt/SystemExit
propagate and never produce a falsely completed report.

`validate` checks manifest metadata/path safety; it does not assert that audio and
contexts exist or can be decoded. A full run performs those checks per utterance.

The default `evaluate(context_policy="ordinary")` requires targets to belong to
the exact loaded term set whenever a context ID is declared. Mismatches become
prepare failures before calling inference. Null context remains a supported
no-context control, explicitly labelled `no_context_control` when it has targets.
For a corpus where every target must be context-derived, use `context_policy="strict"`
(CLI `--context-policy strict`), which also rejects targeted null-context rows.
Intentional wrong-context/withheld-target controls use `context_policy="diagnostic"`
and a required nonempty `experiment_label` (CLI `--experiment-label`). These rows
score normally and retain `targets_absent_from_context`, `context_condition`,
and the exact inference context snapshot. Summaries count absent targets and
diagnosed rows, including prepare failures. Record target-origin context identity
separately in caller provenance, e.g. `target_origin_context_id`; it cannot be
inferred from a withheld inference context. An existing manifest can therefore
support deliberate ablations without changing its scoring targets.

## Metric definitions and measurement labels

- **TermAcc**: exact, case-sensitive target hits / distinct target terms, pooled
  across successful utterances. A target matches only if no Unicode word character
  (letter, digit, underscore) touches either end. Internal punctuation/spacing is
  literal. `useStateful`, `my_useState`, and `UseState` do not match `useState`;
  `useState()` does. Dots/hyphens outside a term are boundaries. Overlapping target
  names are scored independently. No targets means null, not perfect accuracy.
- **TermFA**: distinct context terms present in the hypothesis and absent from the
  reference, using the same exact boundaries, divided by successful utterances.
  Repeated hallucinations of one term count once in that utterance. A correctly
  referenced term cannot be a false alarm; context-free utterances have zero FA.
- **WER**: NFKC, lowercase, remove Unicode punctuation, split whitespace, then
  Levenshtein word errors. Apostrophes/hyphens/underscores are removed rather than
  replaced: `can't` -> `cant`. Symbols such as `+` are retained. Corpus WER pools
  word-error counts / `max(1, reference_words)`; it can exceed 1. An empty reference
  with output has one error per inserted word; both empty gives zero.
- **Failures**: quality metrics exclude failed utterances and are labelled that
  way. Reports include attempted/succeeded/failed counts, coverage, failures by
  stage, and a conservative attempted-target recall lower bound that counts
  failures as misses. All-failed WER/TermAcc/TermFA are null. Never compare quality
  scores without checking coverage.
- **Latency**: `prepare`, optional `gpu_wait`, `pipeline`, and `total` milliseconds
  measured with `perf_counter`. Total includes preparation, lock wait, pipeline,
  output conversion, and scoring. Pipeline excludes preparation/scoring/lock wait.
  Engine setup/import before `evaluate` is outside these timings. Cold loader and
  resampler imports inside evaluation are included. Wall timing summaries include
  failed attempts for which a timing exists. p50/p95 use linear interpolation.
- **Stages**: explicitly supplied `PipelineOutput` timings are labelled
  `pipeline_reported`; unspecified stages stay unmeasured. Stage times are not
  added to total: overlapping/parallel stages can legitimately differ from it.
- **RTF**: latency seconds / actual loaded audio seconds. Corpus/stage RTF is
  duration-weighted, using only rows with both that timing and valid duration;
  each summary exposes `rtf_count`. Manifest duration is preserved as metadata,
  never substituted for a measured loaded duration. No usable duration means null.

`evaluate(provenance={...})` accepts JSON-serializable caller declarations:
`pipeline_id`, `model`, `checkpoint`, `configuration`, `seed`, and additional
experiment metadata. Cache/startup/execution defaults are explicitly `unknown`.
Use `cache_mode` = `fresh`/`cached`/`mixed`/`unknown`, `startup_mode` =
`cold`/`warm`/`unknown`, and `execution_mode` = `model`/`scripted`/`replay`/`unknown`.
`benchmark_eligibility` is `unknown` by default, or caller-declared `eligible`,
`fixture`, or `ineligible`. A fixture should always declare `fixture` and
`scripted`. `PipelineOutput(..., execution={...})` overrides classifications per
row, allowing mixed cache state within a run; the existing two-argument wrapper
and app `as_evaluator()` remain compatible. Classification is not proof of model
execution and never derives from historical `Transcript.latency_ms`.

Reports retain a unique run ID, selected IDs, callable identity, git revision and
dirty status, Python/package versions, and audio/context file SHA256 per prepared
row. Hashes are null when an injected loader supplies non-file audio. File hashing
is included in preparation wall time. Inputs must remain unchanged during a run.
Startup/model construction before `evaluate` remains unmeasured; `cold` is only
a caller classification. Summary `timing_groups` and Markdown separate both wall
and reported stage timings by pipeline/model/checkpoint/configuration and cache,
startup, execution state. Overall timing fields remain descriptive pooled wall
statistics for compatibility; they do not establish fresh model latency.

## CLI and offline fixture

From the eval worktree (or the merged repository), in PowerShell:

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONPYCACHEPREFIX = 'D:\contextvoice-data\cache\eval-pycache'
$env:NUMBA_CACHE_DIR = 'D:\contextvoice-data\cache\eval-numba'
# Use the main shared venv once uv sync completes. CPU fallback is usable now.
$evalPython = 'D:\contextvoice-data\lead-check-venv\Scripts\python.exe'
& $evalPython -m pytest tests/eval -q -o cache_dir=D:/contextvoice-data/cache/eval-pytest
& $evalPython scripts/eval_fixture.py
& $evalPython -m contextvoice.eval validate D:/contextvoice-data/datasets/eval-fixture/manifest.jsonl
& $evalPython -m contextvoice.eval run D:/contextvoice-data/datasets/eval-fixture/manifest.jsonl --pipeline scripts.eval_fixture:fixture_pipeline --input-mode utterance --name scripted-fixture --execution-mode scripted --benchmark-eligibility fixture --cache-mode fresh --startup-mode cold
# Real pipeline example after engines land:
& $evalPython -m contextvoice.eval run D:/contextvoice-data/datasets/example/manifest.jsonl --pipeline my_adapter:transcribe --split test --name baseline --gpu-lock
& $evalPython -m contextvoice.eval aggregate D:/path/shard1/report.json D:/path/shard2/report.json --name pooled-shards
```

`scripts/eval_run.py` forwards the same CLI. `run` supports `--limit`, `--output-dir`,
and `--allow-errors`. Exit codes: 0 success, 1 completed report containing failed
utterances, 2 invalid arguments/manifest/import/report I/O. `--allow-errors`
explicitly permits exit 0 despite failure rows. Every report gets a unique directory.
Aggregation validates every row and recomputes scores from reference/hypothesis,
preserves per-row source report/name,
rejects duplicate paths, and accepts evaluation reports of schema version 1.
Use it for disjoint shards; pooling repeated runs intentionally repeats utterances.
Use separate reports for baseline/ablation comparisons.

Pooling rejects incompatible WER normalization, term boundaries, failure policy,
quality policy, benchmark eligibility, reference exposure, context validation
policy, or experiment labels. The implementation only supports its documented
WER/term/failure definitions, even for a single imported report. Source records
retain original measurement/provenance and additional metadata. Legacy file-mode
reports are labelled `legacy_reference_exposed`, and cannot mix with safe runs.
`pooling_policy="repeated_runs"` preserves the existing repeated-run behavior and
reports overlap by (manifest SHA256, utterance ID). Choose `disjoint_shards` (CLI
`--pooling-policy disjoint_shards`) to reject detected overlaps. Duplicate paths,
row IDs within one report, and copied new reports sharing a run ID are rejected.
Different manifest hashes can hide shared physical audio; these overlap counts
are diagnostics, not proof of independent samples. Legacy reports without run
IDs cannot establish copied-run identity.

Unknown statuses, unstructured failures, scored failures, malformed target lists,
nonfinite/negative times, booleans as numbers, and inconsistent metric counts or
ratios are rejected. Imported errors identify source path and row ID; CLI returns
2 before writing a pooled report. New rows store the immutable scoring vocabulary
as `context_terms`, permitting complete TermFA recomputation. Legacy baseline rows
without that field remain supported: false alarm lists are validated as distinct
literal insertions, but their completeness against context is unverified. Public
`aggregate_results` applies the same contract and preserves baseline timing fields.
Summary `metric_validation_counts` exposes rows with complete context validation
versus legacy FA completeness limitations. Baseline-specific fields such as
cache stages, historical timing, and spoken WER remain intact in their harness.

The checked-in fixtures contain three tiny text rows and context JSON. The script
writes three 250 ms silent PCM WAVs on D:. The scripted adapter tests scoring and
I/O; silence is **not speech data**, and these numbers are **not model quality**.
Expected adapter scores: TermAcc **2/3**, TermFA **1/3**, WER **1/8**, coverage **3/3**.
Actual speech quality, ASR/phonetic/decoder/resolver stages, GPU latency, and the
startup end-to-end latency target are **not measured** by this fixture.

Lightweight results are recorded here because this worker owns only
`docs/EVALUATION.md`; the lead may copy a selected Markdown summary into
`docs/results/` after merging. Full row reports and all generated audio stay on D:.

## Validation results

On 2026-10-12, the CPU fallback environment passed **35 tests and 54 subtest cases**
in **2.70 s**, with **no skips**. Ruff checks passed. Checks include actual WAV loading/resampling,
empty/nonfinite audio, shared Transcript/RichTranscript/context contracts,
GPU-lock wrapping with a mock (no GPU), NTFS junction escape, failure exit codes,
Unicode separators inside JSON strings, and count-based report aggregation.

The actual CLI fixture run wrote
`D:/contextvoice-data/runs/eval/20261012T145758712951Z-scripted-fixture-9c96f195/report.json`
and `report.md`: **3 attempted, 3 successful, 0 errors**, **TermAcc 0.6667**,
**TermFA 0.3333**, **WER 0.1250**. Total mean wall latency was **42.53 ms** and
duration-weighted total RTF **0.1701** across **0.75 s** of silent audio.
These timings include cold audio imports and evaluate the scripted adapter only;
ASR/model/GPU stages remain unmeasured. Spending was **$0**, with no model calls.

Runtime dependencies come from the existing scaffold: numpy, soundfile, librosa
(resampling only), and shared config/util dependencies. No dependency declarations
or shared contracts were changed. The CPU fallback environment needed librosa;
it was installed there under the approved D: cache, without torch or GPU packages.

### Hardening validation (2026-10-12)

After rebasing onto main `3bc75c3`, CPU checks passed **152 tests and 54 subtests**
across `tests/eval`, `tests/baselines`, and `tests/app` in **21.72 s**, with no
skips or failures. The eval directory alone has **64 tests and 54 subtests**;
29 new adversarial cases cover safe immutable requests, forged counts/ratios,
unknown status, invalid timings, complete/legacy TermFA validation, policy
compatibility, content identity, pooling overlap, labelled controls, and actual
baseline fresh/cache row interoperability. Ruff and `git diff --check` passed.

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:PYTHONPYCACHEPREFIX = 'D:\contextvoice-data\cache\eval-hardening-pycache'
$env:NUMBA_CACHE_DIR = 'D:\contextvoice-data\cache\eval-hardening-numba'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& 'D:\contextvoice-data\lead-check-venv\Scripts\python.exe' -m pytest tests/eval tests/baselines tests/app -q --basetemp=D:/contextvoice-data/cache/eval-hardening-final -o cache_dir=D:/contextvoice-data/cache/eval-hardening-pytest --junitxml=D:/contextvoice-data/runs/eval-hardening/pytest-final.xml
```

The actual hardened CLI run used `--context-policy strict`, `--execution-mode
scripted`, `--benchmark-eligibility fixture`, `--cache-mode fresh`, and
`--startup-mode cold`. It wrote
`D:/contextvoice-data/runs/eval-hardening/20261012T153555302587Z-hardened-scripted-fixture-1bdb4000/report.json`
and Markdown: **3 attempted, 3 successful, 0 errors**, TermAcc **0.6667**, TermFA
**0.3333**, WER **0.1250**, **0.75 s** silent audio. Total mean callback/preparation/
scoring wall time was **71.8965 ms/utterance**, total duration-weighted RTF
**0.287586**. This includes first-process audio imports and file hashing, but no
model construction or model execution. Real speech quality, model/stage/GPU
latency, and startup E2E remain unmeasured. New dependencies **none**; spend **$0**;
model calls **0**, GPU jobs **0**, network requests **0**.

The independent review files remain read-only and unmerged here. When integrating
them, their reference-copy oracle must be replaced with explicit scripted outputs
for valid metric tests; reference-leak characterization should assert pipeline
failure. Remove fixed strict xfails and update old provenance-loss assertions.
Intentional context-mismatch tests must opt into labelled diagnostic mode. This
implementation deliberately provides no reference-aware inference mode.
