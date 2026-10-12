# Diagnostic resolver model comparison on frozen controls

Worker `resolver-models`, branch `w/resolver-models`. This experiment replaces
only the model used by the resolver-controls v3 experiment. It is a diagnostic
comparison on **previously reviewed TEST examples**, not a new blind holdout.
The inherited resolver implementation, original controls report, frozen data,
candidate inventories, prompts, lexical thresholds, and three DEV-derived
vetoes are unchanged. No additional prompt or guard tuning is permitted.

## Fixed protocol recorded before paid inference

The complete protocol is written to
`D:/contextvoice-data/runs/resolver-models/plan.json` before the first paid chat.
It stores the exact system prompt, every DEV/TEST message hash, selected model
IDs, fixed prices, configuration, frozen artifact hashes, runner source hash,
Git commit, and preparation timestamp. Each inference row additionally stores
the complete actual `messages`, raw response, candidate decisions, vetoes,
returned model ID, usage, original client latency, cost, and ledger request ID.

Plan prepared: `2026-10-12T17:02:31.781291Z`; first paid reservation:
`2026-10-12T17:02:43.760465Z`. Plan SHA256:
`750519dc8641ba805f62b3f9226cf6a64c48bcec52119b5f88c35713e15c169f`.
Frozen v3 artifact SHA256:
`f906a31af1798f55981c99c3db00695b4e0754528d00e9d5b023327a9c802317`.

Two intended stronger general-purpose alternatives from different families:

| Exact OpenRouter model ID | Input / million tokens | Output / million tokens |
|---|---:|---:|
| `anthropic/claude-sonnet-4.5` | $3.00 | $15.00 |
| `deepseek/deepseek-v3.2` | $0.259 | $0.80 |

Availability and fixed public prices were checked using the shared client's
`contextvoice.llm._pricing`, whose source is
`https://openrouter.ai/api/v1/models`. These are named model IDs, not dynamic
router aliases. Returned IDs are retained to reveal routing differences.
Price availability does not guarantee endpoint availability or schema support;
any rejection is retained. No direct paid HTTP is used.

The system prompt is the unchanged `CHOICE_NOTE` in
`src/contextvoice/resolve/controls.py`, SHA256
`8b976d610edea5eb74c4481ca0f22cb3cdee4bc3250ae44b3b69b0ee3cb87e7e`.
The user prompt is the unchanged `choice_messages` serialization of each
frozen v3 `prompt_data`; regenerated candidates are checked for equality
before inference, and both split request sets are hashed in the fixed plan.
Neither prompt accepts references or target labels. References enter only
the shared `score_text` scorer after inference.

Run order: both models on **DEV56** (46 negatives, 10 positives), then both
on **TEST69** (54 negatives, 15 positives). Both context-only and biased
candidate inventories are measured. The configuration stays frozen throughout:
temperature 0, JSON response mode, 256 output tokens, 60-second timeout,
original lexical config and vetoes. Only accounting changes to tag
`resolver-models`, `budget_usd=3`; the global budget remains $20. The shared
client serializes paid calls, reserves conservative cost before dispatch, and
retains possibly billed timeout reservations. The full sum of all conservative
call reservations is not an upfront charge: each successful call settles before
the next reservation. The preregistered rough token cost estimate is $1.2547.

The runner stops dispatch at a budget error and scores remaining rows as base
fallbacks. A model's HTTP 400/401/402/403/404/429 marks it unavailable for the
rest of that split, retaining the original error/status and all denominators.
There are no automatic retries, alternate models, or schema repairs.

## Measurements

### DEV56 (46 negative, 10 positive clips)

`Context` and `Biased` name the two unchanged candidate inventories. Costs
are resolver-only dollars; latency is original client-call median in ms.
GPT-4.1-mini rows reuse the original frozen v3 report and are not new calls.

| Model / inventory | TermAcc | Negative insertions | FA total / clip | Micro WER | Median ms | Call cost | Invalid schema / calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-4.1-mini / Context (original) | 10/10 (100%) | 0/46 | 0 / 0.0000 | 5.168% | 1,163.1 | $0.02461880 | 0/53 |
| GPT-4.1-mini / Biased (original) | 10/10 (100%) | 0/46 | 0 / 0.0000 | 5.168% | 1,161.1 | $0.02009800 | 0/53 |
| Sonnet 4.5 / Context | 3/10 (30%) | 0/46 | 0 / 0.0000 | 6.460% | 7,009.7 | $0.38551200 | 51/53 |
| Sonnet 4.5 / Biased | 3/10 (30%) | 0/46 | 0 / 0.0000 | 6.460% | 7,054.8 | $0.39032400 | 52/53 |
| DeepSeek V3.2 / Context | 9/10 (90%) | 0/46 | 0 / 0.0000 | 5.426% | 1,550.6 | $0.00970211 | 0/53 |
| DeepSeek V3.2 / Biased | 8/10 (80%) | 0/46 | 0 / 0.0000 | 5.685% | 1,652.4 | $0.00944770 | 0/53 |

Each model/inventory has three no-choice/no-call clips, included in the 56
scored clips. Total new DEV cost: **$0.79498581**, from 212 successful client
calls. Sonnet returned valid schema only three times across both inventories;
all its DEV outputs equaled the base transcript. Its zero insertions therefore
cannot be presented as successful semantic selection. Of its 103 invalid
responses, 45 used all 256 completion tokens. Prose/Markdown preceding or
surrounding JSON violates the unchanged strict schema; responses are not
extracted or repaired.

DeepSeek's DEV misses were ordinary option-zero selections on `Claude`
requests: context-only `As cloud to review the patch`, and biased `Ask Cloud
to review the function/module`. All its 106 DEV responses passed schema.
Neither new model triggered a DEV veto; the original GPT-4.1-mini v3 needed
25 context and 26 biased vetoes. These observations are diagnostic on exposed
DEV, not a new generalization claim.

### TEST69

The unchanged TEST stage is in progress. Final paired results and ledger
reconciliation will be recorded after it completes.

TermAcc uses exact case-sensitive bounded target matches. TermFA counts
distinct false terms from the same fixed 16-term inventory used by the original
controls experiment. WER is micro-aggregated normalized word edit distance.
Negative insertion clips have at least one false term. Invalid schemas,
ordinary option-zero selections, no-choice abstentions, call errors, and budget
or availability skips remain in all relevant clip/target denominators.

Client latency is from original successful fresh model calls and includes
pricing/ledger waits and HTTP. Saved Whisper ASR decoding is excluded. Resume
marks reused saved calls and retains original timing rather than presenting
cache-read time as new inference or end-to-end latency. Failure attempt wall
times are recorded separately; no successful client latency is invented for
failed or skipped calls.

## Limits and interpretation

These are 125 distinct clean synthetic Kokoro waveforms with saved actual
Whisper tiny.en CPU hypotheses, not human dictation. Candidate generation is
lexical: no acoustic phones, G2P, new ASR, GPU, Ollama, model downloads, heavy CPU
jobs, or dependency installation. The TEST set has been exposed and reviewed.

Candidate-only reconstruction prevents edits outside offered ranges but cannot
guarantee correct semantic selection. **Correction to the original report's
candidate-coverage interpretation:** the saved frozen prompts actually offer
`AuthProvider` at index 2 on all three failed TEST auth-component clips.
`Provider` is index 1; the model chose it. The slot covers only `provider`, so
the preceding `off` / `off the` remains outside the editable range. A stronger
model can select `AuthProvider` and improve TermAcc, but cannot completely
repair that phrase. All 15 TEST target spellings are present in the frozen
options. This is selection ambiguity plus span-boundary coverage, not absence
of the target option. The original report remains unchanged. Zero
out-of-inventory terms is not evidence of zero hallucination or zero TermFA.
The three DEV-derived vetoes remain heuristic guards, with no generalization
guarantee. Schema fallbacks can improve negative insertion counts by preserving
base text while losing positive corrections; both effects must be reported.

Another frozen span-boundary limitation affects `useState`: the slot in
`Update U-State inside the search component` covers only `State`. Selecting
the offered canonical option produces `Update U-useState ...`. The shared
bounded-presence metric counts `useState` as a TermAcc hit after the hyphen,
but normalized WER still records one wrong word. Thus the original 12/15
TermAcc does not mean 12 fully repaired sentences. The frozen scorer and
candidate ranges remain unchanged; neither target presence nor an in-range
choice guarantees a correct complete identifier phrase.

Git changed two inherited Python files from LF to CRLF during rebase. The
verifier permits this exact line-ending conversion for Python source only;
all dataset/report hashes remain byte-exact, and exact system/payload hashes
still enforce identical prompts and candidate inventories.

## Reproduce and verify

All scripts and tests are owned worker files. All run/cache/temp artifacts live
under `D:/contextvoice-data/runs/resolver-models/`.

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/resolver-models/src'
$env:PYTHONPYCACHEPREFIX='D:/contextvoice-data/runs/resolver-models/pycache'
$env:TEMP='D:/contextvoice-data/runs/resolver-models'
$env:TMP=$env:TEMP
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_model_compare.py prepare
# DEV/TEST can incur spend for rows missing from the exact saved cache.
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_model_compare.py dev
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_model_compare.py test
# Offline: exact frozen response validation/reconstruction + metrics/ledger audit.
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_model_audit.py
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/resolver_models tests/resolve -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/resolver-models/pytest-final
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check scripts/resolve_model_*.py tests/resolver_models --no-cache
```

New dependencies: none. Shared-file changes requested: none. No JavaScript
changes; JavaScript verification does not apply.
