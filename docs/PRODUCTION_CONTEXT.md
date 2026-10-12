# Production context ablation

`scripts/context_ablation.py` audits the frozen 600-utterance synthetic corpus against
the independent production `collect(repo=...)` API, then creates a separate paired
dataset view. It uses only local CPU/filesystem operations. No ASR model, network,
GPU, LLM, paid service, or new dependency is needed.

## Reproduce

Use this worktree's source with the completed shared environment:

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/context-ablation/src'
$env:PYTHONDONTWRITEBYTECODE='1'
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/context_ablation.py snapshot --repeats 3 --output D:/contextvoice-data/runs/context-ablation/production-snapshot-new
& $python scripts/context_ablation.py view --snapshot D:/contextvoice-data/runs/context-ablation/production-snapshot-new --output D:/contextvoice-data/datasets/synth-coding-production-new
& $python scripts/context_ablation.py verify --source D:/contextvoice-data/datasets/synth-coding-production-new
& $python -m pytest tests/context_ablation -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/context-ablation/pytest-tmp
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
100. Scoring references/targets never enter collection, selection weights, chat,
Markdown, or model input. Full/top16/top64 coverage means case-sensitive exact term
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
