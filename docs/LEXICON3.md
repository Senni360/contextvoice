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

## Saved-output measurements

Engineering defaults were fixed before replay using synthetic unit fixtures;
there was no threshold fitting on public/test/private transcripts. The extended
policy searches 256 terms, six forms and six heard words; the v3 comparator uses
128 terms and its existing narrower bounds. The result is the complete policy
comparison, not an isolated pronunciation or indexing ablation.

Public saved lecture replay: 219 hard clips / 237 caption-derived targets plus
20 controls / 24 targets. Emitted target offerings **117/237 → 152/237**;
all 24 raw-correct control targets remain unchanged and receive no target
alternative. Including controls, raw-or-offered availability is 141/261 →
176/261. Total alternative volume is 165 → 324; overlap selection hides eight
previous alternatives. All 239 plain outputs are unchanged. These publisher
captions are a public diagnostic reference, not the user's gold. No resolver
acceptance, new transcription, GPU job or cloud call was measured here.

Real corpus replay uses all **396 prior-context-associated recordings**, with
raw and postprocessed baselines separate: **792 records**, 782 nonempty and ten
empty/skipped. The other 320 recordings have no eligible preceding context and
are excluded from contextual analysis. Source language flags and timestamp-only
thread association remain heuristic/provisional, not human-verified.
Total distinct per-record emitted alternatives are **33 → 170**, with 137 new
alternatives and no lost alternatives. Plain text changes: **0**.

- English DEV, 289 recordings per baseline: raw 14 → 60; post 13 → 56.
- Dutch DEV, 52 per baseline: raw 1 → 23; post 0 → 15.
- Undetermined DEV, 21 per baseline: raw/post each 1 → 1; four empty per baseline.
- English date-test, 27 per baseline: raw 1 → 7; post 2 → 7.
- Undetermined date-test, seven per baseline: 0 → 0; one empty per baseline.
- Dutch contextual test and mixed strata: absent, **not measured**.

CPU candidate-stage timing (index preparation excluded, actual wall clock, one
replay process, arm-isolated index/query caches, shared process-global G2P cache):
English combined n=632 p50/p95 **35.217/481.242 ms**; Dutch n=104
**27.054/738.667 ms**; undetermined n=46 **1.589/10.696 ms**.
English date-test raw n=27 **43.188/488.535 ms**, post n=27
**65.214/675.438 ms**. This is offline candidate generation, **not ASR, upload,
Stop→text or Stop→editable latency**. Cold/long-span tails remain material.

A frozen in-flight U DEV snapshot contains 89 eligible context-bearing saved
records (88 nonempty, one failure). Independent-source checks accept 24
record/reference comparisons, but they contain **zero silver target terms**;
the two target terms in the common provisional overlay belong to no-context
clips. Real-voice silver target coverage therefore has **no denominator** and
is not measurable from that snapshot. There are 28 emitted alternatives versus
zero from v3; this is candidate volume, not accuracy or accepted recovery.
Unchecked app/T3 text never supplies a reference. Accepted correction accuracy,
genuine wrong changes and user-gold accuracy remain **not measured**.

Aggregate summaries and private proposals are under
`D:\contextvoice-data\runs\s3-t-lexicon\`: `public-fresh-v1`,
`real-baselines-full-v3`, and `real-silver-dev-v1`. Only aggregates enter git.
`records.jsonl` preserves id/arm/engine_family/reference_exclude_families,
heard output and failures; U's gold rescore can consume it. Proposals live only
in private `metadata.proposals` for review. Gold scoring must precede memory
ingestion; user-confirmed memory is a later-context input, never a test label
fed back into candidate generation.

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/lexicon_coverage.py --corpus D:\contextvoice-data\datasets\user-dictation-s3 --baseline both --max-per-stratum 0 --output D:\contextvoice-data\runs\s3-t-lexicon\new-baseline-run
& D:\contextvoice-data\venv\Scripts\python.exe scripts/lexicon_coverage.py --corpus D:\contextvoice-data\datasets\user-dictation-s3 --hypotheses D:\contextvoice-data\runs\s3-u-eval\records.jsonl --references D:\contextvoice-data\runs\s3-u-eval\silver-dev-provisional.jsonl --reference-kind silver --max-per-stratum 0 --output D:\contextvoice-data\runs\s3-t-lexicon\new-silver-run
```

The script freezes configuration/input hashes, checks prior message timestamps,
excludes documented English-forced Dutch/mixed records, keeps language strata,
and retains failures in reference denominators/saved records. Silver requires
two agreeing source families disjoint from the scored family and upstream
dependencies. `--reference-kind user-gold` accepts only explicit-user-review
reference overlays. U owns the completed-pack one-command gold workflow and
silver→gold agreement reporting; this worker neither populates memory nor scores
unreviewed answers. Never use `public-caption` for unchecked T3/app text.

Validation: **37 project-lexicon/coverage tests passed** offline/CPU; existing
context/fusion regression **435 passed, one Windows privilege skip**. Ruff and
diff whitespace checks pass. Repository build smoke produced 500 bounded terms
and 64 ranked hint names. No new dependencies or shared-file changes are needed.
