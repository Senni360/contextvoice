# Context-side speech repair research

Round 2 closes the non-oracle audio/phone union with the frozen acoustic selector:
see [context-union.md](context-union.md) for TEST55 29/58 FA1, fresh raw rescue
147/237 FA15, latency and the phone-only merge recommendation. The report below
preserves the separate round-1 results.

Worker: `w/s2-x-context-theory`; tag `s2-x-context`, cap $1.50.
Development artifacts: `D:/contextvoice-data/runs/s2-x-context`.

Completed 2026-10-13, before the 21:15 deadline. **Best frozen TEST ablation:
23/58 TermAcc (39.66%), FA1**, versus the supplied historical local baseline
19/58 (32.76%), FA1. The preselected primary arm scored **20/58, FA1**. These
are modest seen-source replay gains; the best ablation was not the DEV winner.

## Protocol

Develop on the immutable balanced technical DEV: 55 lexical clips, 66 missing
targets, and 10 successful-raw controls. Use exactly the publisher's raw Whisper
hypotheses, contexts and fixed per-clip false-alarm inventory. All original
inventory terms remain eligible for FA scoring, including inactive terms.
Generate candidates from heard text and context before scoring reference labels.
Use the unchanged GPT-6 Luna structured choice resolver, with `llm.chat` and the
worker's budget tag. No reference or target labels enter prompts.

Learn confusion pairs exclusively from DEV reference/raw alignment; require
current context presence and plausible text-derived phonetic distance. Remove
each clip's own contribution for DEV memory evaluation. This is not a calibrated
probability or independent acoustic evidence. The balanced dataset is a
source-disjoint **seen-source replay**, with four overlapping speakers, not a fresh
blind test. Freeze source/input hashes and all settings before one TEST run.

## DEV miss taxonomy

The historical local pipeline recovered 6/66. Remaining targets:

- 19 absent from the exact context inventory (28.8% of all targets).
- 34 present but never offered (51.5%).
- 7 offered but rejected (10.6%).
- 6 recovered (9.1%).

This counts a target offered anywhere in a clip. Two offers for XML incorrectly
anchor to the ordinary word "example"; candidate coverage alone overstates useful
recall. Of the seven rejected offers, five are plausibly located and two anchor
to unrelated words. The replay runner additionally scores automatic
reference-aligned span recall; that alignment can undercount a correct span when
repeated/disfluent phrases align ambiguously (one LED example). It is a diagnostic,
not gold span annotation.
Of the 19 absent exact spellings, three have a case-folded inventory match; 16
have no such match. Almost all are first mentions rather than extractor misses:
only `html` already appears verbatim in prior snippets. Some present terms are
deleted entirely by Whisper, so pronunciation expansion cannot repair them.

## Implemented hypotheses

`context.spoken_candidates` is an opt-in, CPU-only proposal wrapper. It preserves
the v3 generator and exact heard text. It adds acronym word/letter-name forms,
compound/dot/slash spoken forms, bounded whole-token matching, and pairs of
context-known acronyms for fused strings such as XMLHTB. Composite output is
permitted only when both supplied entities support the letters. New candidates
have unknown 0/0 timestamps and `phones=None`; they are never selected here.

An LLM expands only the unlabelled DEV inventory (193 distinct terms), with up to
three aliases per existing entity. It cannot add an absent term. A separate
21-pair confusion memory learns heard-to-term mappings from DEV; replacement
always requires the same entity in the current context. TEST uses the frozen
memory, never its own references. DEV leave-one-clip-out checks prevent a clip
from benefiting from its own learned pair, but are not leave-source-out checks.

The existing resolver serializes the top 64 terms and only the start of each
snippet. The focused context experiment moves supplied candidate entities first
and selects bounded, verbatim prior mentions, prioritizing recent occurrences.
Aliases reach the resolver as spoken forms. This does not enlarge the entity
inventory or supply reference text; changed weights control serialization order.

## Audio embedding diagnostic

The obtainable model is [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2),
revision `914f7f89142e33e77833254d9c9b90c3cef7303b`. Its audio encoder maps to the
same text embedding space; see [Google's multimodal guide](https://ai.google.dev/gemma/docs/embeddinggemma/multimodal-embeddinggemma-with-sentence-transformers).
Use the already downloaded checkpoint on D:, with the vision tower disabled,
bf16, mean pooling and L2 normalization. Text uses the documented document prefix;
audio has no text prefix. The short GPU job uses `gpu_lock` and releases VRAM.

One diagnostic uses 24 DEV target-span queries, 23 terms and 22 clips. Reference
alignment locates raw-word timestamp crops with 120 ms padding; labels never enter
embedding inputs. This optimistic **oracle-location** diagnostic cannot establish
end-to-end accuracy. Rank each crop against that clip's complete context inventory:

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| EmbeddingGemma 2 audio | 11/24 | 15/24 | 15/24 | 0.551 |
| Text G2P phone matching | 13/24 | 16/24 | 16/24 | 0.627 |
| Uniform chance (expected hits) | 0.958/24 | 2.874/24 | 4.790/24 | — |

Audio is above random but below phone matching overall. It supplies four unique
top-1 hits (`NOM`, `remote control`, `AMI`, one `HTTP`), giving an oracle union of
17/24. That union has no operational selector and is not a measured repair win.
No audio reranking is enabled in the tested text pipeline.

Pillow 12.3.0 was installed while probing the multimodal processor. The final
audio runner uses the existing Transformers tokenizer/audio feature extractor
directly and does not require Sentence Transformers or torchvision. The batched
waveform path avoids Transformers 5.19.0's singleton feature-extractor shape bug;
soft-token expansion matches the official processor's two stride-2 mask steps.

## DEV results and freeze

The final DEV round, with identical saved raw hypotheses and full FA inventory:

| Arm | TermAcc | FA | Candidate recall@1 / @3 / @5 |
| --- | ---: | ---: | ---: |
| Historical code + Luna | 6/66 | 6 | 13 / 13 / 13 |
| Fresh code + Luna | 5/66 | 6 | 13 / 13 / 13 |
| Spelling rules | 20/66 | 8 | 25 / 26 / 26 |
| Spelling rules + DEV memory, leave-one-clip-out | 20/66 | 8 | 25 / 26 / 26 |
| Existing candidates + focused context | 8/66 | 6 | 13 / 13 / 13 |
| Rules + LLM forms + focused context, **primary** | 23/66 | 8 | 25 / 26 / 26 |
| Same + DEV memory, leave-one-clip-out | 22/66 | 8 | 25 / 26 / 26 |

All ten DEV controls retain their exact successful raw output, FA0. DEV raw was
0/66, FA6. An earlier fresh baseline yielded 7/66; the observed 5–7 range warns
against attributing a one-target change to a deterministic improvement.

Expansion-only LLM forms left final DEV recall@3 unchanged at 26/66, and produced
no consistent benefit over spelling rules. One nonselected LLM-form-only DEV arm
had a provider-incomplete response and retained raw text; it was not retried.
Every selected frozen arm completed without errors. No TEST calls were retried.

Most DEV candidate gains are twelve XML/HTTP labels across six clips from one
lecture. They therefore offer weak evidence of generalization to a different
lecture. The focused view repairs a real transport defect: only 12/16 offered
clip/entity pairs appeared in the old serialized context, versus 16/16 after
focusing; three clips previously lost at least one offered entity.

`frozen.json` was written before TEST at 17:19 UTC, with the source/data hashes,
explicit defaults, model/prompt dependencies, aliases, DEV-only memory and the
five selected arms. `rules_focused` is the primary arm chosen on DEV. Frozen
source copies live in `frozen-sources/`; candidate equivalence was checked for
all 520 DEV clip/variant pairs after final grammar/path guards. The TEST-start
marker is exclusive, and every source/input pin remained intact after the run.

The five arms are one predeclared frozen TEST experiment, rather than successive
TEST-tuned policies. The same clip/context/candidate request reuses its result
within that experiment; different contexts or candidate scores get fresh calls.

## Frozen TEST results

55 lexical real clips, 58 raw-missed targets, plus ten successful-raw controls:

| Arm | TermAcc | FA | WER | Candidate recall@1 / @3 / @5 |
| --- | ---: | ---: | ---: | ---: |
| Raw Whisper | 0/58 | 0 | 189/1121 = 16.86% | — |
| Supplied historical local baseline | 19/58 | 1 | 14.90% | 24 / 26 / 26 |
| Fresh matched code + Luna | 18/58 | 1 | 168/1121 = 14.99% | 24 / 26 / 26 |
| Spelling rules, original resolver context | 18/58 | 1 | 168/1121 = 14.99% | 24 / 26 / 26 |
| Existing candidates + focused context | 20/58 | 1 | 165/1121 = 14.72% | 24 / 26 / 26 |
| Rules + LLM forms + focused context, **primary** | 20/58 | 1 | 165/1121 = 14.72% | 24 / 26 / 26 |
| Same + frozen DEV memory, **best ablation** | 23/58 | 1 | 163/1121 = 14.54% | 25 / 27 / 27 |

All 325 TEST clip/arm rows completed: 141 structured choice calls and 184
no-candidate/no-call rows, with zero failures. All ten controls remain exactly
unchanged in all arms, FA0. Controls' ten already-correct targets are excluded
from the 58-target headline. TermAcc counts exact target presence per clip;
FA is the total over the fixed original inventory, not just offered terms.
Recall@k counts a target offered among the top k alternatives at any retained
span, excluding the heard option. Automatic localized recall is identical for
these TEST rows.

The primary arm has four target wins and two losses against the fresh matched
baseline. The best memory ablation has six wins and one loss (net +5); compared
with the historical 19/58 result it improves by four targets, 6.90 percentage
points. A frozen secondary arm winning on TEST is exploratory evidence, not a
new primary selection or permission to tune TEST further. Gains are concentrated
in AMI terms (NITE, NXT, Pernilla, teletext), and ordinary context controls are
only ten clips. No statistical or population accuracy claim follows.

Memory contributes only **one new recalled TEST target** beyond the primary
arm. The other accuracy changes arise from altered spoken-form evidence/ranking
and model choices, not a large candidate-recall improvement. Rules' big DEV gain
did not transfer to TEST; focused context accounted for the observed
matched outputs here. The best arm remains far below the supplied cloud result,
40/58 FA3; this work does not establish local/cloud parity.

## Recommendation and integration

**Merge the experiment and offline tests behind explicit opt-in; do not change
product defaults.** Prioritize the bounded resolver context view; the expanded
candidate generator adds exposure without new TEST recall, and the memory result
needs a fresh human-speech evaluation with more ordinary-word controls. Leave
audio retrieval as a diagnostic: it trails expanded phone matching overall.

Integration belongs to the shared pipeline owner:

1. Keep the original context inventory for FA/accounting and ordinary defaults.
   In an experimental adapter, call `spoken_candidates.suggest(transcript, ctx,
   config=..., aliases=..., memory=...)` with a prepared frozen configuration.
2. Pass `spoken_candidates.resolver_context(ctx, rich, aliases=..., memory=...)`
   to the existing structured choice resolver. `rich.plain()` remains exact
   heard text until that resolver selects an offered option. Composite proposals
   contain two individually supplied acronyms; they need not be original terms.
3. Prepare/cache pronunciation expansions with the background context refresh.
   Learn project memory from user-confirmed corrections, with current context
   presence required. Do not ship the benchmark's names/confusions as a global
   automatic replacement dictionary. No shared pipeline/CLI files were edited.

No new paid batch is planned after TEST. The in-flight frozen batch used its
original LLM client and completed without retries; it was not restarted mid-run
after the lead's ledger-lock update. Its client timings include lock contention
and are not a provider-request latency benchmark. A future paid batch should
merge the lead's updated client and restart imports first.

Validation: **246 passed, one skipped** across context and the original v2/v3
suggestion suites; Ruff passes. Worker ledger spend including reservations is
**$0.047628**, well below $1.50. One short locked GPU retrieval job completed and
released VRAM; no further GPU work is scheduled. No new model downloads. Pillow
is the sole package installed during probing; there is no mandatory new runtime
dependency or requested edit to shared contracts/configuration.

Artifacts on D: `dev-taxonomy.json`, `dev-transport-audit.json`,
`dev-focused-v4/{candidates.json,resolved.jsonl,resolved-summary.json}`,
`frozen.json`, `TEST_STARTED.json`, `test-frozen-v1/{summary.json,resolved.jsonl,
resolved-summary.json}`, `audio-dev-v3/{selection.json,rows.json,summary.json}`,
and `final-audit.json`. These retain the exact inputs/outputs and paired changes.

## Commands

Use `D:/contextvoice-data/venv/Scripts/python.exe`,
`PYTHONPATH=<this worktree>/src` and
`CONTEXTVOICE_ENV=C:/Users/senni/contextvoice/.env`.

```powershell
python scripts/context_theory_s2.py diagnose
python scripts/context_theory_s2.py expand
python scripts/context_theory_s2.py dev --output D:/contextvoice-data/runs/s2-x-context/NEW_DEV
python scripts/context_theory_s2.py dev-resolve --output D:/contextvoice-data/runs/s2-x-context/NEW_DEV
python scripts/context_theory_s2.py freeze --output D:/contextvoice-data/runs/s2-x-context/NEW_DEV --config D:/contextvoice-data/runs/s2-x-context/frozen.json
python scripts/context_theory_s2.py test --output D:/contextvoice-data/runs/s2-x-context/NEW_TEST --config D:/contextvoice-data/runs/s2-x-context/frozen.json
python scripts/context_audio_retrieval_s2.py --output D:/contextvoice-data/runs/s2-x-context/NEW_AUDIO
```

The TEST runner refuses changed source/input hashes and a second invocation via
an exclusive TEST-start marker. All prompts, audio paths, confusion observations,
model aliases and outputs stay on D:; no recordings or chat text are committed.
