# Sprint 3 project lexicon

Owner `s3-t-lexicon`, branch `w/s3-t-lexicon`, cloud budget $0.

`contextvoice.context.project_lexicon.build_project_lexicon(repo=None,
prior_context=None, prior_messages=(), before=None, options=None)` returns a
`ContextBundle`. It reuses bounded, deterministic repository traversal, symbol
extraction, filename collection, gitignore/vendor/generated exclusions and
secret redaction. Structured npm, PEP 621/Poetry, requirements and Cargo
dependencies contribute package names only, excluding scripts/registry values.
Git subjects are bounded by bytes/commit count/time; only commit timestamps
strictly before the cutoff contribute. No subprocess stderr is exposed.

Timestamped T3 messages require an explicit timezone-aware cutoff. Missing,
equal and future timestamps are excluded, then messages are sorted and bounded.
`prior_context` is caller-attested strictly preceding context. Sent messages are
context only, never gold, silver, acceptance labels or correction-memory training.
Historical evaluation must omit `repo` or use a checkout pinned before the clip;
the current checkout is not historical context. Clips with no genuine prior
context are excluded from contextual coverage. Handy raw and postprocessed
outputs are separate unchecked baselines, never references.

`enrich_project_forms(ctx, max_forms=12)` adds literal camel/snake/acronym and
filename readings, including `useState` → “use state”, `JSONParser` → “jason
parser”, and spelled-out acronyms. Inputs are copied. No private labels or
semantic aliases generate vocabulary. User-confirmed memory supplied by X may
be merged by the caller; this module never learns from sent-message diffs.

`ranked_boost_terms(ctx, top_n=64, query=None, max_chars=3000)` returns ranked
written names, bounded by count and characters. U must put these in an actually
supported **OpenRouter** context interface and record unsupported keyword
features. This module invents no provider keywords and calls no provider.

`contextvoice.fusion.lexicon_candidates.LexiconIndex(ctx, config=None)` builds a
reusable phonetic key/length index. `.search(heard, top_k=5)` returns
`LexiconMatch(term, spoken_form, distance, score)` objects with `.text`.
Exact phone keys are retained; other queries use a bounded unit-edit shortlist
followed by feature-weighted phone distance. Nearest search is approximate
outside that shortlist. No lexical-similarity prerequisite hides sound-alikes.
`LexiconConfig(language='nl')` supports Dutch G2P; default is `en-us`.
English/Dutch/mixed evaluation strata remain separate; text G2P is not ASR.

`suggest(transcript, ctx, config=None, index=None)` unions existing v3 proposals
with up to six heard-word phonetic matches. Heard text stays first, `.plain()`
is exactly unchanged, correctly spelled context terms are protected, and actual
word times are copied only when alignment agrees. Scores are similarity
heuristics, not probabilities or acoustic evidence. Missing G2P fails closed.
Overlap selection can hide alternatives; report emitted candidate coverage.
Build the index during context preparation, then pass it on repeated calls.

From this worktree in PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/lexicon_build.py --repo "$PWD" --output D:\contextvoice-data\runs\s3-t-lexicon\context.json
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/project_lexicon -q --basetemp D:\contextvoice-data\tmp\s3-t-lexicon-check
```

Coverage measurements and final validation will be appended after saved-output
replay. Accepted corrections and genuine wrong changes are **not measured** by
this proposal-only module; user gold requires explicit future review answers.
No new dependencies or shared-file changes are required.
