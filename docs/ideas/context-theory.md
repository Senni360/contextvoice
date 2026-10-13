# Context-side speech repair research

Worker: `w/s2-x-context-theory`; tag `s2-x-context`, cap $1.50.
Development artifacts: `D:/contextvoice-data/runs/s2-x-context`.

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
recall. The replay runner additionally scores reference-aligned span recall.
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

## Status

DEV candidate recall@3 increased from 13/66 to 26/66. Resolver/context ablations
and the frozen TEST run are being completed; this development number is not a
TEST accuracy claim. Final measurements and merge advice will replace this status.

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
