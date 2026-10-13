# Context ranking

Sprint 2 ranks an independently collected **wide candidate pool** before applying
the ASR vocabulary budget. Reuse `ContextRanker` in the service; ranking never
collects files or reads T3 state itself. The caller supplies prior conversation,
recent file paths and working diff. Do not pass an evaluation reference, scoring
targets, or the future dictation into these inputs.

## Model verified 2026-10-13

The current model is [Google EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2),
not the older `embeddinggemma-300m`. The Apache-2.0 checkpoint has 740M total
parameters and a selectively loadable 270M text path. Its projected token
representations have 768 dimensions. We disable the audio/vision towers, use
mask-aware mean pooling including prompt tokens, and normalize in float32.
Inputs use the documented code-retrieval query and titled-document prefixes.
CPU uses float32; explicit CUDA uses bfloat16, never float16.

Primary implementation references:
[Google model documentation](https://ai.google.dev/gemma/docs/embeddinggemma/multimodal-embeddinggemma-with-sentence-transformers),
[Transformers model documentation](https://huggingface.co/docs/transformers/model_doc/embedding_gemma2).
HF metadata was public/ungated; verified revision
`914f7f89142e33e77833254d9c9b90c3cef7303b`. Local assets live at
`D:/contextvoice-data/models/embeddinggemma-2`. Runtime loading is local-only
and does not download or run remote code. Existing Transformers 5.19.0 and
PyTorch 2.11.0 suffice; sentence-transformers is not required.

## Service integration

Import directly from `contextvoice.context.ranking`; `context/__init__.py` is unchanged.

```python
from contextvoice.context import CollectOptions, collect
from contextvoice.context.ranking import ContextRanker

ranker = ContextRanker(
    backend="auto", device="cpu", cache_size=8192,
    cache_path="D:/contextvoice-data/runs/s2-ranking/service-embeddings.sqlite3",
)
pool = collect(repo=repo_path, options=CollectOptions(max_terms=5000))
ranked = ranker.rank_context(
    pool, query=current_task, top_k=64,
    recent_messages=prior_messages, recent_files=touched_paths,
    diff=working_diff, live_context=live_bundle,
)
diagnostic = ranker.last_stats
# At service shutdown:
ranker.close()
```

Messages and file paths are chronological, newest last. `live_context` is another
independently collected `ContextBundle`; the union retains exact case-sensitive
written terms and merges duplicate aliases/sources. Only supplied candidates can
be selected. Input terms are copied and output weights preserve ranking through
the existing `ContextBundle.top_terms()` API. The convenience function is
`rank_context(ctx, query="", top_k=64, service=ranker, ...) -> ContextBundle`.

`lexical` avoids model inference. `auto` and `embedding` attempt local embeddings
and fall back to lexical on missing/incompatible assets, invalid vectors or GPU
contention. A diagnostic reports only the exception class, never error text.
Use `clear_cache(retry_embedding=True)` to retry an asset/dependency failure.
Lexical scoring combines exact written/spoken mentions, recent message mentions,
matching touched-file provenance, IDF-weighted identifier parts and a compressed
collector prior. Semantic cosine adds a bounded boost below exact-mention boosts.
These scores are relevance weights, not calibrated correction probabilities.

CPU is the live-service default: warm ASR can already hold the GPU lock on another
thread. Explicit CUDA inference takes `gpu_lock`, loads weights onto GPU only
inside it, and moves weights back to CPU before releasing it. Do not use CUDA
ranking from inside an already-held ASR lock.

The embedding LRU is bounded to 8,192 vectors by default. Optional D: SQLite
persistence stores hashed document keys and normalized vectors, namespaced by
verified model revision, local config hash, checkpoint timestamp, encoder type,
input length and ranking version. Normalized CPU/float32 and CUDA/bfloat16 vectors
share an index, allowing a short GPU preparation job to supply a CPU-only live
service. The two precision paths are compatible but not bit-identical.
It retains at most `cache_size` rows globally. A changed query
encodes just the query; changed aliases/sources/related snippets invalidate
affected documents. Sixteen complete ranking results are cached in memory, so
unchanged requests avoid rescoring. `last_stats.cached_result` distinguishes this
path. Indexing checkpoints every 512 new documents; interruption or GPU contention
retains completed chunks for a later request. Every CUDA chunk releases the lock
and frees GPU allocations before the next chunk. Use different cache files for independent processes; a single service
serializes concurrent calls with an internal lock.

## Commands and measurement policy

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/s2-ranking/src'
$env:CONTEXTVOICE_ENV='C:/Users/senni/contextvoice/.env'
$env:PYTHONDONTWRITEBYTECODE='1'
$python='D:/contextvoice-data/venv/Scripts/python.exe'
& $python scripts/context_rank.py rank --context D:/path/context.json --query 'Fix authentication' --backend lexical --top-k 64 --output D:/contextvoice-data/runs/s2-ranking/ranked.json
& $python scripts/context_rank.py compare --backend lexical --output D:/contextvoice-data/runs/s2-ranking/new-lexical-run
& $python scripts/context_rank.py compare --backend embedding --device cuda --gpu-timeout 1 --output D:/contextvoice-data/runs/s2-ranking/new-embedding-run
& $python -m pytest tests/context/test_ranking.py -q -p no:cacheprovider --basetemp D:/contextvoice-data/tmp/s2-ranking-new-test-run
```

Comparison verifies unchanged sprint-1 manifest bytes and pinned clean repos,
collects 5,000 terms per repo within the collector's existing file/byte limits,
then ranks against fixed repo README text. Optional `--queries` is a JSON mapping
of context IDs to **independent prior-task queries**; never derive these from the
manifest. Every selection is finished before the scoring pass reads references
or targets. No query/settings tuning uses coverage outcomes.

`coverage.json` measures full-inventory, selected top16/top64, and actual
Whisper token-budgeted hint membership against the same 600 rows/985 targets,
DEV420 and the existing eligible holdout171/234. It preserves missing targets
in denominators. It also saves collector/ranking timings and backend/fallback
diagnostics. `ranked-16` and `ranked-64` are paired dataset views with unchanged
manifest bytes and hardlinked audio; never modify their WAVs. Audio evaluation
must retain `context_policy="diagnostic"` for missing targets and the original
fixed FA inventory when comparing variants.

Coverage is a selection measurement, not acoustic TermAcc/TermFA. README queries
are repo-level context and do not establish live-thread gains. Collection remains
bounded by the existing maximum files and bytes; widening term count cannot
recover candidates from files the collector never read. CPU cold indexing and
model import cost are outside the intended warm per-utterance path: prepare and
rank incrementally before recording/transcription.

## First measured increment

`D:/contextvoice-data/runs/s2-ranking/lexical-readme-5000/coverage.json` uses the
unchanged manifest SHA-256
`20513913139e37001bd2be92efa020168636ba518ca1e3431f187dbca641460d`.
The fixed README query policy and relevance weights were not tuned on its outcomes.

| Coverage count | Sprint 1 | Widened + lexical README ranking |
|---|---:|---:|
| Full inventory, all600/985 | 558 | 863 |
| Full inventory, eligible171/234 | 140 | 196 |
| Selected top16, all600/985 | 46 | 28 |
| Transported top16, all600/985 | 46 | 28 |
| Selected top64, all600/985 | 184 | 35 |
| Transported top64, all600/985 | 109 | 31 |
| Selected top16, eligible171/234 | 6 | 7 |
| Transported top16, eligible171/234 | 6 | 7 |
| Selected top64, eligible171/234 | 48 | 7 |
| Transported top64, eligible171/234 | 30 | 7 |

Widening recovers 56 additional eligible target occurrences without injecting
targets. Broad README ranking loses most of that inventory benefit at a small
selection budget. These selected contexts should therefore remain experimental;
use a real prior-task/live-thread query and measure audio before enabling them
by default. TermAcc, TermFA and live end-to-end latency are unmeasured here.

The first comparison predates complete-result caching: its repeated lexical
scoring timings must not be presented as the new warm cached service latency.
Focused tests: 14 passed; full context tests before the added cache-isolation test:
70 passed, one skip. Scoped Ruff passed.

After adding complete-result caching, a separate 5,000-term Click CPU lexical
service check measured first ranking 656 ms, unchanged fifth request 17 ms,
and changed-query ranking 757 ms (`service-latency.json`). These are individual
rank-only samples, excluding collection, ASR and HTTP; no percentile or end-to-end
latency claim follows from them. A real CPU model smoke returned two finite
768-dimensional unit vectors in 17.8 s including imports/model loading
(`model-smoke.json`). A CUDA Click indexing pass succeeded before the shared GPU
became busy; the interrupted multi-repo CUDA run is not a full coverage result.

## Recovery measurements and cache-only operation

`ContextRanker(cache_only=True, device="cpu", cache_path=...)` permits only
prepared vectors. Missing vectors produce lexical fallback with
`fallback_reason="MissingEmbeddings"`, `cache_hits` and `cache_misses`; the
encoder is never called and its model is never loaded. Unchanged fallback results
are cached too. SQLite `data_version` invalidates these results when another
connection extends the index. CLI `--cache-only --cpu-threads 2` sets NumPy/Torch
thread limits before imports. Use an independent cache copy per worker. New
comparison outputs summarize actual backends and fallbacks as well as the
requested backend; a completed output file does not imply complete embedding.

The completed `embedding-final-readme-5000/coverage.json` is **mixed backend**:
Click and Express used EmbeddingGemma; eight repositories fell back to lexical
after GPU-lock timeouts. Its eligible171 coverage remains inventory196/234,
selected/transported top16 and top64 both7/234. Existing paired cached Whisper
replay at `runs/s2-eval/readme171-embedding-v1/summary.json` uses the frozen171 IDs
and original full production FA inventory: ranked16/64 both22/234, FA81,
WER815/1603; production64 reaches40/234, FA75, WER781/1603; full500 reaches52/234,
FA85, WER765/1603. Raw is22/234, FA81. This is a negative repo-README
postprocessing result, with no measured ASR hint benefit or live-thread claim.

`runs/s2-ranking/recovery-cpu-cache-v2/statistics.json` measures an independent
snapshot containing8,192 vectors of768 dimensions. Express has all2,137 needed
vectors; Click has2,530 misses after LRU eviction. Only Express uses embedding
in this snapshot's ten-repo replay. First CPU rankings took775–2,219 ms;
five unchanged samples per repository took3.8–25.7 ms, including cached lexical
fallbacks. Torch was not imported; encoded vectors/model jobs/GPU jobs/spend are
zero. These are rank-only samples excluding collection, ASR and HTTP.

`runs/s2-ranking/hard-human-v000-prior-lexical-v1` freezes lexical selections
using each independently supplied summary plus its last8 complete prior snippets.
Weights remain unchanged; no DEV/TEST tuning occurred. On the provisional five
genuine lexical DEV misses, inventory covers5/5, top16 hints2/5, top64 hints5/5.
Cached raw/full/rank16/rank64 fusion all recover0/5, FA0, WER18/85. Across all19
DEV clips, all variants score12/21, FA0, WER56/320. The unchanged policy on13
TEST control/formatting clips scores13/16, FA0, WER26/283 for every variant;
there are no hard TEST clips in v000. Coverage alone has not yielded a correction
gain. The set is error-conditioned and provisional, with publisher captions,
not independently listened references; no population-accuracy claim follows.

Freeze a new dataset's maps with `scripts/context_rank.py prepare --contexts
D:/dataset/contexts --output D:/fresh-ranking-run --cpu-threads 2`. This mode
defaults to lexical/cache-only and reads context files alone, using the same
summary/last8-prior-snippet recipe; no manifest or scoring labels enter selection.
Its top16/top64 maps matched the initial v003 preparation for all175 contexts.
V003 is already-scored replay: repair-v2 offered18/98 technical DEV targets with
full context or rank64, versus11/98 with rank16. On its9 TEST targets, offerings
fell2→1 under either budget. Raw/off/heard-first all remain0/N; offering a
candidate is not a correction gain. No ranking feature or weight was retuned.

## Actual GPU run, 18:26–18:32

Same frozen summary/last8 inputs, model revision and weights; balanced is seen
source-disjoint replay, fresh is original TEST source/speaker/family holdout with
provisional captions and ASR-error conditioning; no outcome tuning.

Actual EmbeddingGemma backends: **130/130 balanced and 269/269 fresh**, zero
fallbacks or timeouts. Balanced's6,076 vector requests required607 distinct new
vectors plus5,469 cache hits; fresh encoded424 distinct vectors. Both private
indexes retain768-dimensional vectors below the8,192 cap. Encoder chunks remain
bounded at512 and checkpointed. Both processes exited and released the GPU at
18:32, before the18:40 deadline. Fresh includes219 technical clips,20 controls
and30 formatting clips; technical/control results below exclude formatting.

| Technical set | Full coverage | Actual hints16 /64 | Frozen v3 offers full /16 /64 |
|---|---:|---:|---:|
| Balanced DEV55,66 targets |47|33 /46|13 /6 /13|
| Balanced TEST55,58 targets |55|49 /54|26 /22 /25|
| Fresh TEST219,237 targets |216|211 /215|117 /115 /117|

Balanced lexical hints16/64 were30/42 DEV and43/51 TEST. Actual semantic
ranking improves selection, but cached unprompted ASR + conservative fusion or
frozen v3 heard-first **does not improve accepted recovery**: every full/rank16/
rank64 output retains DEV0/66, FA6, WER182/987; balanced TEST0/58, FA0,
WER189/1121; fresh TEST0/237, FA3, WER553/4904. All use the original fixed
FA inventory. Balanced20 controls remain20/20 FA0 WER0; fresh20 controls
remain24/24 FA0 WER0/437. Fresh reference-absent v3 technical offers are38/36/38
for full/16/64, plus one control offer; these are unaccepted candidates.
ASR hint effects and LLM gains are unmeasured by this run. No ASR, paid calls,
downloads or new dependencies were used.

Results are under `D:/contextvoice-data/runs/s2-ranking/` in
`balanced-technical-v1-actual-embedding-r3` and
`fresh-performance-v1-actual-embedding-r3`: `frozen-selection.json`,
`coverage.json`, `paired-summary.json`, `paired-metrics.jsonl`, and ranked
context directories. `actual-r3-replay.py` freezes generated outputs before
reading scoring labels. Balanced cache-only CPU preparation reproduced both maps
exactly, all130 semantic with0 encoded: first-rank p50 16.2 ms and repeated
p50 0.35 ms, excluding collection/model load/ASR/HTTP.

`prepare` stays lexical/cache-only by default. Actual inference requires
**all three** `--backend embedding --device cuda --no-cache-only` flags:

```powershell
# Only run new GPU encoding during an authorized GPU window; choose fresh outputs.
& $python scripts/context_rank.py prepare --contexts D:/contextvoice-data/datasets/s2-hard-human-balanced-technical-v1/contexts --output D:/contextvoice-data/runs/s2-ranking/new-actual-run --backend embedding --device cuda --no-cache-only --gpu-timeout 1 --cpu-threads 2 --cache D:/contextvoice-data/runs/s2-ranking/new-private-index.sqlite3
& $python D:/contextvoice-data/runs/s2-ranking/actual-r3-replay.py D:/contextvoice-data/datasets/s2-hard-human-balanced-technical-v1 D:/contextvoice-data/runs/s2-ranking/new-actual-run
```
