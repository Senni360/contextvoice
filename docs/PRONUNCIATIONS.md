# Optional coding-term pronunciation enrichment

```python
from contextvoice.context.pronunciation import enrich_context, EnrichmentOptions

enriched = enrich_context(ctx)
# Or bound candidate enumeration per term:
enriched = enrich_context(ctx, options=EnrichmentOptions(max_added_forms=8))
```

This offline opt-in adds literal spoken readings to existing terms. It returns
independent `ContextBundle`/`Term` objects and lists, preserves exact written text,
order, weight, source, kind, summary, snippets, and cached IPA. Existing forms stay
first and are never removed. With cached IPA and no explicit forms, the written
text becomes the first form, preserving the previous implicit primary reading.
No absent packages are injected. No ASR, model, network, GPU, or LLM call occurs.

Readings match whole underscore/hyphen/dot/path components and camel/acronym
boundaries, including `PyTorch`, `pytest_configure`, `parseJSON`, `SQLModel`, and
`AuthProvider.tsx`. They never match an arbitrary substring such as `hypytest`
or `myjsonparser`. Enumeration uses the first 16 combinations by default, per
term, and skips terms above 100 characters or outside ASCII identifier/path
characters. Caps are configurable nonnegative integers; zero disables generation.
An implicit IPA primary form may add one preservation entry beyond the candidate
cap. A fixed enumeration prefix guarantees idempotence at the same options.

The literal-reading table includes pytest, PyTorch, Pydantic, JSON, SQL, JSX/TSX,
npm/pnpm, CLI/API/HTTP(S)/HTTPX, FastAPI, NumPy/SciPy, SQLAlchemy, TypeScript,
JavaScript, TensorFlow, sklearn/scikitlearn, and Vite. Other package names such
as requests, Flask, Click, Rich, Express, pandas, and Zod already have ordinary
literal readings; this module does not invent semantic descriptions for them.

## Grounding and scope

Primary project docs establish spelling and usage:

- [pytest hook reference](https://docs.pytest.org/en/stable/reference/reference.html)
  documents `pytest_configure` and other `pytest_` hooks.
- [PyTorch](https://pytorch.org/projects/pytorch/) and
  [Pydantic](https://docs.pydantic.dev/latest/) establish their package names.
- [JSON](https://www.json.org/json-en.html),
  [TypeScript JSX/TSX](https://www.typescriptlang.org/docs/handbook/jsx.html),
  [npm](https://docs.npmjs.com/about-npm/), and
  [SQLite SQL](https://www.sqlite.org/lang.html) ground the literal abbreviations.
- [NumPy](https://numpy.org/doc/stable/), [SciPy](https://docs.scipy.org/doc/scipy/),
  [FastAPI](https://fastapi.tiangolo.com/), [HTTPX](https://www.python-httpx.org/),
  [SQLAlchemy](https://docs.sqlalchemy.org/), [TensorFlow](https://www.tensorflow.org/),
  [scikit-learn](https://scikit-learn.org/stable/), and
  [pnpm](https://pnpm.io/) establish the remaining literal coding names.
- [Vite's guide](https://vite.dev/guide/) explicitly gives `/vit/`, like “veet”.

Letter-by-letter forms and `py`/`pie`, `num pie`, `sigh pie`, and `sequel`
are hand-authored common literal reading candidates. Except for Vite, the linked
docs are spelling evidence, **not claims that projects prescribe these readings**.
The concrete `pie test configure` miss came from the task brief. No saved ASR
errors are copied into the table. `Jason`, “cloud” for Claude, “state hook” for
useState, package descriptions, and arbitrary synonyms are deliberately absent.

## Downstream policy and integration request

Pronunciation candidates are context evidence, not automatic replacement authority.
Canonical ambiguity rules for “use state” and “click house” remain fusion-owned.
This module adds no forms to those names, changes no relevance weights, and does
not bypass confidence, margin, timing, or canonical ambiguity gates. Shared forms
for different written terms remain alternatives. Existing caller-supplied forms
are preserved; callers are responsible for their provenance.

Requested from the lead: collector-owned `CollectOptions(enrich_pronunciations=False)`
with strict boolean validation, followed by `enrich_context(ctx)` only when enabled.
An optional package re-export belongs to the collector owner. Until then, import
this module directly. No collector/shared/pyproject changes belong to this worker.

G2P may phonemize enriched **context candidates** for the phonetics lexicon. Never
use those generated readings to create reference IPA, audio labels, alignments,
or recognition output. Saved recognized-phone rows are the acoustic input.

## Offline validation

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\pronunciations\src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/pronunciations -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/pronunciations/pytest
```

Initial result: 39 tests pass without network/GPU. Real phone/ASR diagnostic results
will be recorded separately under `D:/contextvoice-data/runs/pronunciations`.
No new dependencies, no model inference, no spend.
