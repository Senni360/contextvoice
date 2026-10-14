# D: public developer vocabulary (dev_terms.jsonl)

**What.** A large, self-contained lexicon of developer terms with spoken forms and realistic
speech-recognition mishearings. Workstream T calls for a fallback candidate source, because local
ASR often has *no* candidate for `useState`, `kubectl` or `EmbeddingGemma` in its vocabulary at all.
This artifact is that source; it is public (no user data) and committed to the repo.

**Artifact.** `data/lexicon/dev_terms.jsonl` — 4,170 unique terms, 61 categories, 4,217 spoken
forms, 4,157 mishearings, ~471 KB. Source lines: `data/lexicon/parts/*.src` (21 files).

**Format** (one JSON object per line, exactly the shape requested):

```json
{"term": "useState", "category": "react-api", "spoken": ["use state"],
 "misheard": ["you state", "use stayed", "used state"], "notes": ""}
```

**Coverage.** React/Next/Vue/Svelte APIs and hooks (react-api 67, next 40, vue 23); languages and
runtimes (language 122); Python ecosystem (python 204, python-stdlib 131, py-package 411);
JS/TS/web APIs (js-api 149, web 60, js-package 152, npm-package 409); Rust and Go (rust 115,
Go ~90); CLI and git (cli 181, cli-git 81); cloud/devops (cloud-aws 63, devops 76, kubernetes and
docker, cloud-gcp 24, cloud-azure 12); databases/queues 123; testing 100+; editors/IDEs 111;
identifier shapes 186; HTTP/web 147; file names 138; AI/LLM models, providers and 2025–2026 names
(Claude Opus/Sonnet/Haiku/Fable, GPT-6.1 Sol, Gemini, Gemma, EmbeddingGemma, DeepSeek, Qwen, Llama,
Mistral, Whisper, Parakeet, Muse Spark, MiMo, Composer, Cursor, Codex, OpenRouter, T3 Code, vLLM,
LoRA, RAG, MCP).

**Mishearing policy.** Every mishearing is an acoustic confusion, never a typo: homophones
(`claude`→`cloud`, `jest`→`just`, `yarn`→`yearn`, `kafka`→`kaf ka`), word splits and joins
(`useState`→`you state`, `bitbucket`→`bit bucket`), spelled-out acronyms (`json`→`j s o n`) and
common-word substitutions (`test`→`text`, `model`→`modal`, `api`→`appy`). 3,571 terms carry 1–4
mishearings. 599 well-known names carry none: their only realistic confusion is already a canonical
`spoken` form, and inventing weak variants would put noise into the candidate index.

**How.** `scripts/d_vocab_build.py` reads the `.src` files and writes the JSONL. Hand-authored
lines give term, category and (optionally) spoken/misheard; the builder derives whatever is missing
(camelCase/snake_case/dotted splitting, acronym spelling, pronunciation table) and then derives
mishearings from a hand-written confusion table plus productive ASR-shaped rules. Output is
byte-stable, so the artifact can be regenerated and diffed.

```powershell
python scripts/d_vocab_build.py                 # rebuild data/lexicon/dev_terms.jsonl
python scripts/validate_dev_terms.py            # valid JSON, unique terms, non-empty spoken, counts
python -m pytest tests/d_vocab -q               # offline checks, no network, no GPU
```

**Limits.** Not measured against audio: no TermAcc/ASR evaluation yet, so the entries are a
candidate source, not a calibrated boost list. Ranking the top-N per context, feeding it to the
cloud keyword APIs and adding Dutch/mixed-language terms are the obvious next steps.
