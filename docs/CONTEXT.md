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
UTF-8 source/text files, skips symlinks, binary data, dependency/build/cache directories,
lockfiles, `.env*`, private keys, and credential/secret filenames. Root and nested
`.gitignore` globs and simple negation are honored; an ignored parent directory cannot
be re-included. `CollectOptions(ignore=("generated/", "*.generated.ts"))` adds globs.
Secret assignments, private-key blocks, and recognizable API tokens are removed before
terms/snippets are built. This is heuristic filtering: review collected context before
sharing it, particularly when repositories contain unusual secret formats.

Spoken forms split camelCase, snake_case, and acronym boundaries. For example,
`getHTTPResponse` becomes `get h t t p response`; `AuthProvider.tsx` includes
`auth provider dot t s x` and `auth provider`. Exact original strings remain in `text`.

Weights combine saturated occurrence frequency, inverse document frequency, a small
offline English common-word heuristic, identifier/file/proper-name bonuses, and source
recency/relevance. Scores are deterministic (no mtime or wall clock). Ties sort by exact
text. These are relevance scores, not probabilities; weights may exceed one.

Defaults: 500 terms, 1,000 repo files, 10,000 traversed paths, 256 KB per input/file,
8 MB total bytes, 100 chat messages, 12 snippets of 500 characters, 100 characters per
term. All numeric options are nonnegative; zero disables that output/input category.
Explicit Markdown/chat inputs use the byte budget before repo scanning.
Unreadable, non-UTF-8, binary, and secret files are skipped. Collection does not parse
ASTs or implement every Git ignore escape/glob feature, and the common-word list is
English-focused. Text at a byte limit may end in a partial identifier.

JSON APIs: `to_dict`, `from_dict`, `save_context`, `load_context`. Interchange uses
the shared `{summary, snippets, terms}` manifest schema, including optional cached IPA.
Minimal term entries are accepted; invalid field types/weights are rejected.

Run offline tests in PowerShell after the shared environment sync completes:

```powershell
$env:PYTHONPATH = 'C:\Users\senni\contextvoice-wt\context\src'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/context -q
```

While the shared CUDA environment is installing, use the lead-approved CPU fallback
`D:\contextvoice-data\lead-check-venv\Scripts\python.exe` with the same `PYTHONPATH`.
The initial offline suite passed 37 tests in 0.57 seconds; one filesystem symlink
test skipped because Windows symlink creation privileges were unavailable.
