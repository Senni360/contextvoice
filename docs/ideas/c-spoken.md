# Spoken forms + sound-alike index (w/s3-c-spoken)

Pure-Python library at `contextvoice.lexicon` for workstream **T** (candidate generation)
and **S** (phonetic proposal gate). Complements `w/s3-t-lexicon`, which builds the project
lexicon bundle and optional eSpeak G2P `LexiconIndex` in `fusion.lexicon_candidates`.

## API

```python
from contextvoice.lexicon import spoken_forms, SoundAlikeIndex, sound_distance

forms = spoken_forms("useState")          # ["useState", "use state", ...]
index = SoundAlikeIndex(["useState", "PyTorch"], max_forms=24)
index.search("you state", top_k=5)          # [SoundMatch(term=..., distance=..., score=...)]
sound_distance("clod", "Claude")            # float in [0, 1], ~0 for format-only edits
```

- **`spoken_forms(term)`** — camel/snake/kebab/acronym splits, curated dev pronunciations
  (JSON→jason, SQL→sequel, k8s, @scope/pkg, extensions, version digits).
- **`SoundAlikeIndex(terms)`** — build once per lexicon; `.search(heard, top_k=5, max_words=4)`
  returns ranked `SoundMatch` with metaphone keys + Levenshtein distance, n-gram blocking.
- **`sound_distance(heard, proposed)`** — min distance over proposed written form and its
  spoken variants; case/format-only pairs return `0.0`.

## Benchmark

`tests/lexicon_spoken/test_phonetic_index.py::test_benchmark_20k_under_5ms` builds ~20k
identifiers, runs 200 queries, and asserts **p95 < 5 ms** on CPU (no G2P, no GPU).

Optional manual run:

```powershell
$env:PYTHONPATH="C:\Users\senni\contextvoice-wt\s3-c-spoken\src"
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/lexicon_spoken/test_phonetic_index.py::test_benchmark_20k_under_5ms -q `
  --basetemp D:\contextvoice-data\tmp\s3-c-spoken-bench
```

## Integration

### w/s3-t-lexicon

After `build_project_lexicon` / `enrich_project_forms`, attach spoken forms from this module
when you need richer ASR bias strings than collector defaults:

```python
from contextvoice.lexicon import spoken_forms

extra = spoken_forms(term.text)
term = replace(term, spoken_forms=list(dict.fromkeys([*term.spoken_forms, *extra])))
```

Use **`SoundAlikeIndex`** for fast offline candidate lookup when eSpeak is unavailable or
for dev/unit tests; keep **`LexiconIndex`** (G2P) for production fusion when phonemizer loads.

### w/s3-s-gate

Replace or wrap `proposal_gate._distance` with `sound_distance(span.heard, span.proposed)`
for a model-free gate path, or take the minimum of G2P distance and `sound_distance` when
both are available. Thresholds: mishearings in tests stay **≤ ~0.45**; unrelated English
words stay **> ~0.35**. Format-only edits should hit **`safe_case_format`** via distance `0`.

## Tests

```powershell
$env:PYTHONPATH="C:\Users\senni\contextvoice-wt\s3-c-spoken\src"
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/lexicon_spoken -q `
  --basetemp D:\contextvoice-data\tmp\s3-c-spoken-pytest
```
