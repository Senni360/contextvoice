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
- [Vite's guide](https://vite.dev/guide/) explicitly gives `/viːt/`, like “veet”.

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

Run saved-data diagnostics with the shared Python and this worktree's `PYTHONPATH`:

```powershell
& D:/contextvoice-data/venv/Scripts/python.exe scripts/pronunciation_diagnostics.py
& D:/contextvoice-data/venv/Scripts/python.exe scripts/pronunciation_diagnostics.py --contexts D:/contextvoice-data/runs/context-ablation/production-snapshot/contexts --output D:/runs/pronunciations/production-dev
```

Results on 2026-10-12: **47 offline tests pass**. Ruff check/format pass. Coverage,
ranking examples, saved ASR replay, and summary JSON are under
`D:/runs/pronunciations/{pilot-dev,production-dev}`. Earlier identical observations
also live under `D:/contextvoice-data/runs/pronunciations`. No new
dependencies, no model inference, no spend.

The replay verifies the encoded-WAV SHA-256 binding for all **30** actual saved
recognized-phone rows. They come from the CPU ONNX recognizer
`iwillsolvehardestproblem/wav2vec2-xlsr-53-espeak-cv-ft-onnx`, revision
`1bc86aec48933fdced56df9e16bc132152d208e8`, running on Kokoro synthetic audio.
Only **21 DEV** utterances are ranked; **9 test** utterances are excluded. All
three pytest audio examples are test rows, so the `pie test configure` task-brief
example is validated as a unit regression, not a saved-audio improvement claim.
No reference IPA, reference audio labels, or G2P of utterance labels is used.

Frozen pilot contexts: **53/926** terms gain **82** forms; all **39/39** DEV target
occurrences remain retained. **0/39** target distances/ranks improve. For example,
`read_item` remains rank 1, distance 0.0857, and `MyModel` remains rank 4, distance
0.2179. Saved Whisper/Parakeet DEV base transcripts contain 58 missed target
occurrences across 42 rows. Exact-alias replay returns **60/78** target hits both
before and after enrichment, with **0/42** changed outputs. This is saved-row
postprocessing, not a new ASR run or phonetic fusion quality evaluation.

The newer production context snapshot enriches **157/5000** terms with **237**
forms. It retains only **20/39** pilot DEV target occurrences, both before and
after enrichment. Saved alias replay yields **28/78** hits in both versions and
again zero changed outputs/rank improvements. Snapshot retention differs from
the older pilot contexts; enrichment cannot recover absent identifiers. These
numbers must not be presented as a paired ASR or collector quality comparison.

Whole-utterance substring ranks favor short terms and are exploratory retrieval
diagnostics, not timestamped span correctness. Similarity is not confidence.
**Phoneme quality is unmeasured** without independent phone labels. **ASR quality
is not remeasured**; only actual saved DEV rows are replayed. Human speech,
held-out gains, ambiguous short-form precision, and end-to-end latency remain
unmeasured. The current pilot DEV targets rarely exercise the new pronunciation
families; broader coverage needs newly assigned DEV audio, especially pytest,
PyTorch, Pydantic, JSON/SQL, and explicit acronym readings.
