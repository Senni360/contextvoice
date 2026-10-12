# Production context ablation

`scripts/context_ablation.py` audits the frozen 600-utterance synthetic corpus against
the independent production `collect(repo=...)` API, then creates a separate paired
dataset view. It uses only local CPU/filesystem operations. No ASR model, network,
GPU, LLM, paid service, or new dependency is needed.

## Reproduce

Use this worktree's source with the completed shared environment:

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/context-transport/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:TEMP='D:/contextvoice-data/runs/context-transport/tmp'
$env:TMP=$env:TEMP
$env:RUFF_CACHE_DIR='D:/contextvoice-data/runs/context-transport/ruff-cache'
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/context_ablation.py snapshot --repeats 3 --output D:/contextvoice-data/runs/context-ablation/production-snapshot-new
& $python scripts/context_ablation.py view --snapshot D:/contextvoice-data/runs/context-ablation/production-snapshot-new --output D:/contextvoice-data/datasets/synth-coding-production-new
& $python scripts/context_ablation.py verify --source D:/contextvoice-data/datasets/synth-coding-production-new
& $python -m pytest tests/context_ablation -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/context-transport/pytest-tmp
```

Default inputs are `D:/contextvoice-data/datasets/synth-coding`, the frozen
`synth-coding-pilot`, and ten clones under `D:/contextvoice-data/repos`.
Outputs must be on D:; existing snapshot/view directories are refused. An interrupted
snapshot has no completed freeze; an interrupted view retains a `.building-*`
directory for investigation and never publishes it as the requested view.

The snapshot verifies all frozen input fingerprints, clean clone status, and the
exact repository commit pins. Every collection runs in a fresh Python interpreter,
three times per collector/repo, alternating production/standin order. Repeated bundles
must match, and recollected standin contexts must equal frozen contexts. Production
uses default `CollectOptions`, 500 returned terms; standin uses its frozen default
cap of 100 (express returns 26). Scoring references/targets never enter collection,
selection weights, chat, Markdown, or model input. Full/top16/top64 coverage means case-sensitive exact term
membership, counted by manifest target occurrences; distinct and complete-row counts
are also saved. It assesses the returned bundle, not unbounded candidate recall.

`snapshot.json` contains options, source hashes, implementation hashes, pins,
per-repo/split coverage, missing targets, and raw/median timings. Collection time
excludes imports; process wall time includes startup/imports. Both exclude context
serialization/loading in a future application. OS file caches and concurrent CPU
activity are uncontrolled: these are fresh collector/process measurements, not cold
disk, cached application, acoustic, or production service latency guarantees.

## Paired view and evaluation policy

The ready view is `D:/contextvoice-data/datasets/synth-coding-production/`.
Its manifest bytes exactly match the frozen original, retaining IDs, audio paths,
references, scoring targets, source, speaker, and split. `source=synth-kokoro` continues
to describe the audio; `provenance.json` records `context_source=production` explicitly.
Only `contexts/*.json` comes from the independent production snapshot. WAVs are
hardlinked inside the view, with a bounded small-file copy fallback. All paths resolve
within the dataset root. Do not write hardlinked audio: its bytes are shared with the
original. The original manifest, context files, recipes, and freezes are never edited.

The builder requires both original manifest and frozen fingerprint hashes to match
the snapshot before materializing any view. `bindings.jsonl` associates each ID with unchanged audio/reference/spoken hashes and
both original/production context hashes. `fingerprints.json` covers every view file
except itself. The original `hint-transport.json` inspects the character prefilter
in `context_hints()` without loading a model. Its historical "fully transported"
fields mean character-prefilter membership only; they do not verify the engine's
joint BPE token budget or faster-whisper decoder prompt.

## Actual offline token transport audit

Audit the existing frozen inputs into a **separate** JSON result:

```powershell
& $python scripts/context_ablation.py transport --snapshot D:/contextvoice-data/runs/context-ablation/production-snapshot --production-view D:/contextvoice-data/datasets/synth-coding-production --output D:/contextvoice-data/runs/context-transport/transport-audit-new.json
```

This reads the cached multilingual large-v3-turbo tokenizer at
`D:/contextvoice-data/models/whisper/large-v3-turbo/tokenizer.json`. `--tokenizer`
can name another local D: asset; there is no download fallback. Missing assets or
dependencies fail the audit. The real-tokenizer tests skip only if the asset is absent.
The command refuses existing outputs and outputs within any frozen input tree. It
verifies the source/snapshot freezes and their manifest/fingerprint binding, checks
that the optional production view has identical manifest and context bytes, and
rechecks every input freeze before publishing. It never recollects or rewrites context,
rankings, targets, the original snapshot/view, or their historical reports.

`character_prefilter()` labels `context_hints()` membership explicitly. New snapshots
use a `character_prefilter` field; new views label their `hint-transport.json` as
character-only. The `transport` command records requested deduplicated/stripped terms,
character-prefilter retention, and actual `budgeted_context_hints()` effective terms
separately for top16/top64. Selection runs only on frozen context; target scoring runs
afterward and uses exact case-sensitive membership, never substring matches or
incidental mentions in the summary.

The engine keeps existing prompt/hotword strings when their combined encoded size is
at most 192 tokens; this can include hotwords duplicated in the initial prompt. On
overflow it uses at most 48 whole-word summary tokens and reselects complete ranked
terms within the remaining joint budget. A term that does not fit is skipped, so
later short terms may survive. Character limits still apply. The audit uses the real
installed `WhisperModel.get_prompt` unbound with only `max_length=448`, and checks exact
token equality for the complete hotwords **and** initial prompt, including the native
prefix. No acoustic model is constructed. Settings are multilingual/en/transcribe,
timestamps enabled, no prefix, and no previous generated speech. It checks the
192-token hint cap and space for 248 speech positions within 448 decoder positions.
All 40 frozen-input cases preserve their selected payload; actual top64 selection
omits terms before native prompt construction.

The JSON records source/context/freeze/tokenizer hashes, collector source hashes from
the historical snapshot, current helper/ASR/native tokenizer/prompt source hashes,
package versions, settings, term counts, and all/dev/test/eligible-test/per-repo target
coverage. Engine integration tests capture hint arguments with a fake backend using
the real tokenizer; network and real acoustic-model construction are forbidden.
This measures transport capacity, not acoustic recognition or accuracy.

Targets absent from production context are expected coverage outcomes. Retain these
rows and their original scoring targets. With the canonical evaluator use:

```python
from contextvoice.eval.runner import evaluate
result = evaluate(manifest, pipeline, context_policy="diagnostic",
                  experiment_label="production_context_ablation")
```

Ordinary/strict evaluation would turn missing-target rows into preparation failures;
do not silently report successful-row quality from that run. The baseline harness
owner should carry the same diagnostic label/missing-target metadata into its paired
reports; this worker does not modify shared harness files.

`experiment-policy.json` preserves the baseline owner's exclusion rule: ALL pilot
rows are observed development/smoke, regardless of split. Final full-test selection
excludes either normalized written OR spoken request matching any pilot written OR
spoken request. Normalization is NFKC, casefold, then removal of non-word characters.
This produces 171 eligible test IDs and 9 excluded overlaps, without changing labels.
Fix/save settings on development data first; pair identical IDs/audio/settings between
standin and production. Collection coverage was measured on all rows and is not an
ASR held-out quality evaluation. ASR run requests were routed through the lead to
the baseline owner; this worker launched no ASR jobs.

Results and caveats: [CONTEXT_ABLATION.md](results/CONTEXT_ABLATION.md).
