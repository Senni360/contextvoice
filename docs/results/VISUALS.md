# Pinned report visuals

Worker `w/report-visuals`; offline extraction on 2026-10-12. Cost **$0**;
no inference, network, GPU, model loads, dependency installs, or shared-file edits.

Delivered artifacts in [figures](figures/):

- [Standalone HTML](figures/report-visuals.html): three inline SVGs, local CSS,
  accessible labels, full numeric/source metadata, expandable source fingerprints.
  No external assets, JavaScript, fonts, or CDNs. Ready for the lead's final
  `html_preview` / `html_render`; this worker does not publish it.
- [Exact-term recall](figures/exact-term-recall.svg),
  [quality tradeoff](figures/quality-tradeoff.svg), and
  [cached latency](figures/cached-latency.svg).
- [Pinned data](figures/report-data.json): exact numerators/denominators,
  actual context inventory sizes, individual latency samples, protocol labels,
  policy/catalog freeze hashes, and SHA256 for every read source.

## Evidence and interpretation

The completed `paired-heldout171-whisper-quality` producer has 171 common successful
held-out Kokoro TTS clips, 234 targets and 1,603 reference words. Nine exposed pilot
request overlaps are excluded. All six plain/alias/phone variants are rescored from
their hypotheses with the corresponding frozen dataset context. Saved metrics must
agree with rescoring and with both independent `review-report/audit-round4.json`
and report-side `report-draft/paired-audit-1951.json`; the latter's row-file hashes
must also match. Partial producer states, duplicate IDs, mismatched references,
targets, audio hashes, context inventories, saved metrics, or source changes fail.

| Matching context view | Exact targets: raw → aliases = phones | Micro WER: raw → final | New false terms | Inherited false terms |
|---|---|---|---|---|
| Stand-in; cap100, actual26/100 terms per repo | 22/234 → 129/234 | 815/1603 → 636/1603 | 10/171 = .0585 per clip | 8 |
| Production; 500 terms per repo | 22/234 → 52/234 | 815/1603 → 765/1603 | 4/171 = .0234 per clip | 81 |

Aliases and recognized-phone hypotheses are identical in **171/171 clips within
each view**. Production covers140/234 targets; all94 absent targets stay in the
headline denominator. Raw FA inventories differ, so the 18 versus85 final totals
are not a causal comparison of insertion rates. New terms are set differences
against the paired raw output *within the same inventory*, not final-minus-initial
FA totals. Distinct false terms count once per utterance; they are not necessarily
distinct across the cohort. WER is pooled edit errors/reference words.

Latency is a separate **DEV Pipeline diagnostic**, not the holdout cohort or a
complete production HTTP measurement. Each completed configuration has12 actual
cached-context requests, eight synthetic voices and4.864–5.120s clips. SHA256 of
the selection matches across configurations; all requests have actual context hits.
Within each backend, context hashes and final text match across model lifetimes.
Whisper cached request p95 is4465.89ms per-clip versus1035.48ms retained;
Parakeet8529.43ms versus897.54ms. Linear interpolation uses actual request samples.
Including each retained request's own precollection gives2859.41/2729.36ms.
Retained session loads9242.96/15916.01ms are separate startup costs. No stage
medians are summed or backends pooled. Revisions and host contention differ;
this does not establish controlled speedup, population tails, or joint release
acceptance. Partial HTTP evidence is deliberately omitted from these three charts.
Human-audio benchmarks remain separate.

## Reproduce and verify

Use the existing shared Python and this worktree's source. All temporary files,
test caches, screenshots and exports belong under D:; only small SVG/HTML/JSON
artifacts are committed. Matplotlib is absent, so these are deterministic authored
SVG report graphics, not publication-quality scientific plots. No new dependencies.

```powershell
Set-Location C:/Users/senni/contextvoice-wt/report-visuals
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TEMP = 'D:/contextvoice-data/runs/report-visuals/tmp'
$env:TMP = $env:TEMP
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
$python = 'D:/contextvoice-data/venv/Scripts/python.exe'
# Render existing pinned data and check every original source hash:
& $python scripts/report_visuals.py --verify-sources
# Refresh only when completed source evidence changes meaningfully:
& $python scripts/report_visuals.py --extract --verify-sources
# Portable rendering requires only the committed data and package source:
& $python scripts/report_visuals.py --output-dir D:/contextvoice-data/runs/report-visuals/export
& $python -m pytest tests/report_visuals -q -p no:cacheprovider `
  --basetemp D:/contextvoice-data/runs/report-visuals/pytest-check
& $python -m ruff check --no-cache scripts/report_visuals.py tests/report_visuals
& $python -m ruff format --check --no-cache scripts/report_visuals.py tests/report_visuals
```

Source verification and extraction tests require the completed local D: artifacts.
Rendering the pinned data performs no source refresh or model work. Tests protect
full denominators, matching inventories, failed-source refusal, duplicate IDs,
false-term repetition semantics, changed hashes and sample percentile arithmetic;
the full offline extraction must exactly reproduce committed JSON.

Final verification: **12 tests passed**; scoped Ruff check and format check passed.
The final-width HTML preview at728px had **zero console messages** and2165px
content height. Preview screenshot and metadata are
`D:/contextvoice-data/runs/report-visuals/preview-728.png` and`preview-728.json`;
standalone export copies are in the adjacent`export/` directory. The lead can use
`html_render` with height2000 to scroll the remaining165px, or adjust the final
composition. Source publication and final report reconciliation remain lead-owned;
no edits to `docs/REPORT.md` are made. No persistent browser tab was opened.
