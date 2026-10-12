# Offline context collector

`contextvoice.context.collect(repo=..., markdown=[...], chat=...)` returns the shared
`ContextBundle`, preserving exact term spelling and case. No models, network, GPU,
external wordlist, or additional dependencies are used.

```python
from pathlib import Path
from contextvoice.context import collect, save_context, load_context, CollectOptions

ctx = collect(
    repo=Path("project"),
    markdown=[Path("project/PLAN.md"), "Focus on AuthProvider.tsx and useState"],
    chat=Path("conversation.json"),
    options=CollectOptions(max_terms=300),
)
save_context(ctx, "D:/contextvoice-data/runs/context/project.json")
restored = load_context("D:/contextvoice-data/runs/context/project.json")
for term in restored.top_terms(10):
    print(term.text, term.spoken_forms, term.weight)
```

Strings may be literal text or existing filenames; `Path` means a strict filename
(missing paths raise). Markdown accepts one input or an iterable. Chat accepts plain
text, JSON, JSONL, or parsed dict/list exports. T3 `messages`/`threads` and Claude
`chat_messages`/JSONL message envelopes are supported, including text content blocks.
Only message text is extracted: metadata, system prompts, tools, images, and thinking
blocks are excluded. Export messages must be ordered oldest to newest. The final
100 messages get a linear recency boost; snippets keep the most recent excerpts.
Malformed or truncated JSON-looking exports raise `ValueError` rather than exposing
export metadata as plain text. Increase byte limits for larger exports.

Repo traversal is sorted and bounded. It extracts identifiers and filenames from
UTF-8 source/text files, skips symlinks and Windows reparse points (including junctions),
binary data, dependency/build/cache directories,
lockfiles, `.env*`, private keys, and credential/secret filenames. Root and nested
`.gitignore` globs and simple negation are honored; an ignored parent directory cannot
be re-included. `CollectOptions(ignore=("generated/", "*.generated.ts"))` adds globs.
Repo roots must not traverse linked parents; linked roots raise `ValueError`.
Explicit file inputs reached through a linked parent are skipped. Resolved repo
containment is checked before directory scans and reads. This is a local collection
boundary, not protection against an adversary concurrently replacing filesystem paths.
Secret assignments are removed as value spans, including nested JSON values,
YAML literal/folded/plain continuation blocks, and quoted multiline values. Safe
neighboring fields survive. Plain-text chat is redacted before it is split into
recency-weighted lines. Private-key blocks and recognizable API tokens are removed
before terms/snippets are built. This remains heuristic filtering for unusual formats.

Package source is traversed before docs, tests, examples, playgrounds, and fixtures.
The repo file budget reserves 10% (at least one file when the budget exceeds one)
for docs and 10% for auxiliary files; unused slots go back to source. Docs and
auxiliary files keep those hard subcaps even when the repository is small. The
remaining repo byte budget reserves up to 10% each for those categories when
present; source can use the remainder. All reads still obey the global/per-file caps.
Thus translated docs and dummy test code cannot consume the source file budget.

By default, minified/generated filename patterns and generated-file headers are
excluded. Set `CollectOptions(include_generated=True)` to collect useful generated
API source. Git/custom ignore rules still apply. Code comments, docstrings and ordinary
string literals are masked for identifier extraction. Declarations, Python `__all__`
and explicit re-exports, JavaScript/TypeScript exports, and Markdown backticks supply
structural evidence. Public names such as `Context`, `Text`, and `Request` remain
eligible despite matching the common-word list. Repo prose keeps distinctive names
and marked identifiers; explicit Markdown/chat can also supply ordinary jargon.

Spoken forms split camelCase, snake_case, and acronym boundaries. For example,
`getHTTPResponse` becomes `get h t t p response`; `AuthProvider.tsx` includes
`auth provider dot t s x` and `auth provider`. Exact original strings remain in `text`.

Weights combine saturated occurrence frequency (six occurrences per document,
100 overall), modest inverse document frequency, a small offline English common-word
heuristic, structural evidence, and source recency/relevance. Declarations stay paired
with their source quality, so a test declaration cannot promote a production local.
Ordinary prose and filenames have lower scores than public source identifiers.
Term slots reserve 10% for explicit Markdown/chat, 5% for filenames, and 5% for repo
docs/config names, rounding down. Unused slots return to the global ranking; final
terms still sort by weight and exact spelling. This preserves bounded secondary
context even in a repository with hundreds of public symbols. Scores are deterministic
(no mtime or wall clock), are not probabilities, and may exceed one. Spoken forms and
`Term` objects are generated only for the retained candidates.

Defaults: 500 terms, 1,000 repo files, 10,000 traversed paths, 256 KB per input/file,
8 MB total bytes, 100 chat messages, 12 snippets of 500 characters, 100 characters per
term. All numeric options are nonnegative; zero disables that output/input category.
Explicit Markdown/chat inputs use the byte budget before repo scanning.
Unreadable, non-UTF-8, binary, and secret files are skipped. Collection does not parse
ASTs or implement every Git ignore escape/glob feature, and the common-word list is
English-focused. The lexical mask is a cross-language heuristic, not a complete lexer;
identifiers used only in strings and unusual language syntax may be missed. Directory
roles are name-based. Text at a byte limit may end in a partial identifier. Deterministic
caps can omit source in repositories larger than the scan/read budgets.

JSON APIs: `to_dict`, `from_dict`, `save_context`, `load_context`. Interchange uses
the shared `{summary, snippets, terms}` manifest schema, including optional cached IPA.
Minimal term entries are accepted; invalid field types/weights are rejected.

Run offline tests in PowerShell using the CPU fallback:

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\context-hardening\src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe -m pytest tests/context -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/context-hardening/pytest
```

While the shared CUDA environment is installing, use the lead-approved CPU fallback
`D:\contextvoice-data\lead-check-venv\Scripts\python.exe` with the same `PYTHONPATH`.
The original suite passed 37 tests. The hardening suite adds actual Windows junction,
multiline/nested credential, source-budget, generated opt-in, comment/string pollution,
public-export, secondary-context retention, type-annotation/keyword, and source-quality
regressions. Current result: **58 passed, 1 skipped** (symlink creation privilege).
The actual Windows junction regression passes. Independent
review tests are run read-only with `--runxfail`; all eight selected context checks
pass, including R1/R2/R5/R6/R8. Their markers remain lead-owned. Ruff check/format pass.

## Ten-clone measurements

`scripts/context_measure.py` measures the actual public clones under
`D:/contextvoice-data/repos`, with the normal default collection limits. Its 40 named
API targets are a fixed retention probe, not a comprehensive recall dataset or an ASR
accuracy evaluation. It records exact ranks, top-64 terms, source provenance, document
and byte counts, and wall time. For a paired comparison, save the original collector
from the parent of `fbaf603` under D: and alternate both implementations:

```powershell
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/context_measure.py --baseline D:/contextvoice-data/runs/context-hardening/original_collector.py --warmup 1 --runs 5 --output D:/contextvoice-data/runs/context-hardening/paired-final.json
```

Each implementation gets one unmeasured warmup and five timed collections per repo,
alternating execution order. OS disk caches and other machine activity are uncontrolled.
These are development-machine observations. No collection cache, network, model, or
GPU is used. Interactive callers should reuse context between repository/context
changes rather than collecting it for every utterance.

Final paired results (median wall milliseconds):

| Clone | Original | Hardened |
|---|---:|---:|
| click | 1,314.47 | 1,230.42 |
| express | 664.47 | 545.77 |
| fastapi | 3,181.96 | 1,177.02 |
| flask | 610.53 | 580.69 |
| pydantic | 2,418.57 | 2,082.27 |
| pytest | 2,230.13 | 974.50 |
| requests | 315.09 | 262.56 |
| rich | 1,376.81 | 804.91 |
| vite | 2,325.24 | 1,759.58 |
| zod | 2,084.95 | 1,278.47 |

The sum of per-repo medians falls from 16,522 to 10,696 ms (35.3%). Small-repo
improvements are modest, and raw runs show substantial scheduling/cache variability;
these figures are not a cold-disk or production latency guarantee.

The fixed 40-name probe improves from **29/40 to 40/40** retained in the 500-term
bundle, and from **17/40 to 37/40** in the top 64. FastAPI `APIRouter` changes from
absent to rank 24, with `FastAPI` improving from rank 387 to 11. Vite `createServer`
changes from absent to rank 57; `defineConfig` improves from 65 to 3. Zod `ZodString`,
`ZodObject`, and `ZodError` are retained at ranks 113, 118, and 70, but still miss
the default top-64 ASR hints. All ten bundles preserve 25 filename terms.

Each top-64 list is labelled as 63 identifiers plus the project name by the collector.
Spot-checks show actual library APIs and no `documentation`, `Dummy`, `Foo`, `PR`,
`Added`, `Closes`, `x1b`, `u200d`, `def`, or `yield` entries. These checks assess
ranking pollution, not semantic identifier ground truth or downstream ASR accuracy.
Complete rankings/provenance and all samples are in the JSON output on D:.
