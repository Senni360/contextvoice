# Unified benchmark harness (`contextvoice bench`)

## Question

Sprint 1–3 added many eval scripts (`eval_sprint2.py`, `score_controls.py`, baselines harnesses, silver-label bakeoffs). How do we compare methods on the same denominators in later sprints?

## Method

`contextvoice bench` is an offline-first CLI (also `python -m contextvoice.bench`) with:

- **Eval-set registry** — `data/bench/eval_sets.json`: name, manifest/controls path, label type (gold/silver/synthetic), language, private flag.
- **Method registry** — `data/bench/methods.json`: adapter id (predictions JSONL, wildcard rows, sprint2 results, dictation controls, eval report import).
- **Consistent scoring** — pooled TermAcc, strict context FA (manifest + `fa-inventory.jsonl`), micro WER, latency p50/p95 from saved timings.
- **Run registry** — append-only JSONL on `D:/contextvoice-data/analytics/bench/results.jsonl` with git SHA, config hash, timestamp.
- **Compare** — diff two run ids or `summary.json` files.

Replay never calls ASR or LLM APIs.

### Example (sprint 2 generative Sol, fresh TEST219)

```powershell
$env:PYTHONPATH="C:\Users\senni\contextvoice-wt\an-bench\src"
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli bench replay `
  --eval-set fresh219 --method wildcard-rows `
  --rows D:\contextvoice-data\runs\s2-x-wildcard\round2\fresh-frozen-sol\rows.jsonl `
  --cohort lexical --split test `
  --output-dir D:\contextvoice-data\analytics\bench\replay-fresh-sol-v1 `
  --register --label "S2 Sol full (replay)"
```

## Numbers (replay verification vs REPORT2)

Re-scoring `fresh-frozen-sol/rows.jsonl` on the **lexical** cohort reproduces `summary.json` and the REPORT2 row for generative Sol on fresh TEST219:

| Metric | Replay | REPORT2 / saved summary |
|--------|--------|-------------------------|
| TermAcc | 225/237 (0.949) | 225/237 |
| Strict FA | 4 | 4 |
| Micro WER | 0.03915 (3.92%) | 3.92% |
| Latency p50/p95 (ms) | ~2450 / ~3557 (request) | same scope in saved summary |

Differences to expect elsewhere:

- **Cohort filter** — REPORT2 table is lexical TEST219, not `all` (239 clips / 261 targets includes negative controls).
- **Latency scope** — bench reports saved `request_latency_ms` when present; REPORT2 mixes client/E2E scopes by policy row.
- **Precomputed row metrics** — replay recomputes from manifest reference text; punctuation spacing can differ slightly from legacy row snapshots but pooled counts matched on the frozen Sol run.

## Product meaning

One entry point for sprint analytics agents: register the eval set once, replay saved outputs after policy changes, append to D: registry, compare runs without re-spend.

## Next steps

- Register balanced55 replay paths and private user silver set when manifests exist on D:.
- Add live method adapters that wrap `contextvoice.eval` run provenance (still behind explicit flags).
- Wire CI to `tests/bench` + `eval_fixture` only; optional integration test skips without D: sprint 2 artifacts.
