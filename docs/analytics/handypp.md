# Handy baseline: Whisper large-v3 + Haiku post-processing

**Agent:** handypp · **Branch:** `w/s3-an-handypp` · **Data:** read-only copy `D:\contextvoice-data\user-dictation\handy\history.db` (676 rows).

## Question

What does the user’s current Handy stack actually deliver after ASR, and what must ContextVoice beat or borrow?

## Method

- Compared `transcription_text` vs `post_processed_text` on all rows with post output (667); 466 differ from raw.
- Heuristic multi-label categories per changed utterance; edit size via character/word delta and `SequenceMatcher` ratio.
- **Manual-style tech judgment** on a stratified **80-utterance sample** (40 tech-touching + 40 random changed), plus corpus scan for prompt-listed mappings. No API calls.
- **Builds on** `w/s3-c-miner` (342 heard→intended pairs, language counts on the wider dictation set): we judge *post-processor quality*, not re-export the lexicon. Private artifacts: `D:\contextvoice-data\analytics\handypp\`.

## Corpus shape

| Metric | Value |
|--------|------:|
| Total dictations | 676 |
| Post-process unchanged vs raw | 210 (31%) |
| Changed | 466 (69%) |
| Prompt variants (hash) | 3 (659 rows share primary prompt) |

## What the post-processor changes (changed utterances; tags overlap)

| Category | Utterances | Share of 466 |
|----------|----------:|-------------:|
| Rephrasing / light wording | 243 | 52% |
| Punctuation & casing | 129 | 28% |
| Filler removal | 74 | 16% |
| Tech-term touch (any canonical/mapping edit) | 87 | 19% |
| Deletions (false starts / trim) | 62 | 13% |
| “Meaning change” risk (large insert, Q→answer, big ratio drop) | 86 | 18% |
| Insertions | 41 | 9% |

Most edits are **cosmetic or fluency** (punct, sentence boundaries, `2`/`3` digit normalization, comma splices). Long agent-style dictations often gain paragraphs and cleaner casing without changing intent.

## Edit-size distribution

| Stat | Value |
|------|------:|
| Similarity ratio p50 / p95 | 0.953 / 0.996 |
| \|Δ chars\| p50 / p95 | 0 / 5 |
| Mean char Δ | −7.8 (net shortening) |
| \|Δ words\| p50 / p95 | 1 / 13 |
| Ratio buckets | ≥0.99: 89 · 0.95–0.99: 148 · 0.85–0.95: 91 · &lt;0.85: 138 |

~28% of changed rows are **punctuation-only** (identical alphanumerics).

## Tech terms: fix vs break

Prompt `<speaker>` block drives canonical spellings (Claude Code, git, PWS, Serum, …), explicit mis-hear maps (`get commit`→`git commit`, `cloud code`→`Claude Code`, PWS homophones), and rule 1 (newer prompt): *do not rewrite correct text*.

| Scope | Fixes | Breaks / harmful |
|-------|------:|-----------------:|
| Full changed corpus (judged) | 16 | 8 |
| 80-utterance sample | 7 | 5 |

**~2:1 fix:break** at utterance level; in the sample, **7:5** among rows with an explicit tech verdict (12/80). Fixes are mostly **cloud/claud→Claude( Code)**, **PWS** from PBS-like ASR, occasional **GitHub** casing. Breaks cluster on **over-canonicalization**: **OpenCode→Claude Code** (6 corpus), **Gleim→Claude Code**, **scrum→Serum** (1), treating unrelated tokens as list matches.

Explicit mapping hits in data are **sparse** (e.g. few `get commit`→`git commit` rows); most “tech_term” tags are **casing** (`code`→`Code`) aligned with miner’s noisy pair list—c-miner counts pairs, not quality.

## Dutch clips

Handy-only language heuristic: **61** nl/mixed raw clips; **49** changed after post-processing. **No systematic EN↔NL translation** observed. **3** clips lost Dutch function-word density (trim/rephrase side effect). Miner’s wider corpus: 69 nl + 97 mixed—same “keep language as spoken” rule appears respected.

## Hallucinations / meaning

Rule 8 forbids answering questions; violations are **rare but severe** when they occur (product-name swaps). **8** utterances flagged high-confidence meaning harm (judge_v2); **86** broader heuristic “risk” includes heavy reformat of long prompts—not always wrong, but where ContextVoice must stay conservative.

## How the prompt shapes behavior

1. **Canonical list + maps** → Claude/cloud/PWS/git fixes when Whisper phonetically misses; also causes **OpenCode** collisions because “Claude Code” is overloaded.
2. **Self-correction + filler cut** → shorter output (mean −8 chars).
3. **Formatting rules** → digits, URLs, paragraph breaks on subject shifts (visible on long EN dictation).
4. **Register / no translate** → Dutch preserved; casual tone mostly kept.
5. **Newer prompt clause** (“list fixes errors, does not rewrite correct text”) likely reduces false canon—only 6 rows on early variant.

## Product implications

**Must beat:** Whisper raw + this Haiku pass on **faithfulness** (no product substitution), **latency/cost**, and **consistent tech vocabulary** without 19% of changed clips touching risky rewrites.

**Copy:** Context bundle of canonical terms + spoken forms (from c-miner), targeted homophone maps (git, useState, PWS), light punct/filler/digit normalization, paragraph split on long utterances, strict “no answer the question”.

**Avoid:** Global fuzzy match to canonical names; treating every “cloud” as Claude Code; Serum-style DAW homophones without audio context; miner-style token diffing as quality signal (capitalization dominates pairs).

## Next steps

1. Seed ContextVoice post-ASR rules from prompt maps + c-miner `spoken_forms`, with **blocklist** patterns (OpenCode, unrelated homophones).
2. Regression set from `examples_index.json` ids on D: (OpenCode, Gleim, scrum/Serum, PWS fixes).
3. A/B: punct-only pass local vs LLM for the ~31% already unchanged + punct-only changed rows.
