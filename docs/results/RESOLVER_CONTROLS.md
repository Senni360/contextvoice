# Posthoc resolver controls: actual ASR, lexical/context candidates

Measured 2026-10-12 on branch `w/resolver-controls`. Algorithm commit `4d2da70`.
The frozen held-out experiment uses `openai/gpt-4.1-mini` through the shared
`contextvoice.llm.chat`, tag `resolver-controls`, cumulative $2 tag cap. The
shared $20 global guard remains enforced. No direct HTTP, GPU, Ollama, model
downloads, dependency installation, fusion changes, or decoder changes.

## Evidence and comparison

Inputs are the saved **500 actual Whisper tiny.en CPU outputs** from 125
distinct **clean synthetic Kokoro waveforms**, decoded under four context
conditions by the data-controls worker. The present comparison uses only the
unhinted (`none`) and project-hinted (`project`) hypotheses. It does not decode
audio again. The 125 generated noisy siblings have no saved ASR measurements.
Synthetic TTS is not human dictation or a broad production speech benchmark.

The four paired methods are:

1. `base_unhinted`: saved unhinted ASR, unchanged.
2. `biased_asr`: saved project-hinted ASR, unchanged.
3. `context_rich_resolver`: lexical Rich candidates from the unhinted hypothesis
   and the fixed project's written/spoken forms, followed by candidate-only
   whole-utterance semantic selection.
4. `biased_rich_resolver`: the same unhinted preservation anchor, with saved
   hinted ASR additionally supporting/expanding candidate suggestions. This is
   fusion of hypotheses at the candidate level, not free rewriting of hinted ASR.

`LexicalRich` wraps the shared `RichTranscript` with character ranges and
evidence labels. Candidate zero always retains heard text. A full sentence is
reconstructed using only selected candidate strings at those ranges; gaps,
punctuation, negation, and unrelated ASR errors remain unchanged. Existing
canonical terms are protected against overlapping proposals. Malformed JSON,
wrong cardinalities, booleans, invalid indices, extra fields and excessive
output fail closed to the unhinted base. Transport/budget errors propagate.
Empty speech/no choices do not call a model.

The candidate builder uses character similarity (`SequenceMatcher`, threshold
0.72), up to four-token windows, written names and declared spoken forms. A
saved hinted exact canonical term may support a candidate above a weaker 0.5
lexical gate. Ordinary spoken forms are also offered, e.g. `claws` can suggest
`clause` as well as `Clause`. This is **lexical candidate generation**. There
are **no recognized acoustic phones, G2P, phone timestamps, calibrated acoustic
scores or audio-phone cache inputs**. A pilot cache cannot establish acoustic
evidence for these controls. No claims about recognized controls phones follow
from this experiment.

## DEV-only revisions and failures

DEV contains 56 clean clips: 46 negatives and 10 positives. All revisions below
were made before the freeze; none used pilot/full/held-out test hypotheses.

| DEV version | Context resolver negative insertions | Positive hits | Biased resolver negative insertions | Positive hits | Incremental spend |
|---|---:|---:|---:|---:|---:|
| v1: choices only, preservation prompt | 23/46 | 8/10 | 22/46 | 8/10 | $0.04045160 |
| v2: ordinary/project classification, ordinary options, protect existing names | 16/46 | 6/10 | 20/46 | 5/10 | $0.04530080 |
| v3: simpler strict slot schema + DEV-derived vetoes | 0/46 | 10/10 | 0/46 | 10/10 | $0.04471680 |

DEV baselines: unhinted 0/46 insertions and 3/10 positive hits, WER 6.460%;
hinted 21/46 insertions and 6/10 hits, WER 10.078%. Both final DEV resolver
variants had WER 5.168%. These DEV gains are tuned evidence, not held-out claims.

Prompt instructions alone failed: the model inserted `Provider`, `Clause`, and
`useState` into ordinary language despite explicit examples. The v2 model's
ordinary/project labels did not prevent these choices. Three v2 calls returned
the wrong number of selections; all used the base fallback. Earlier requests
were rejected twice with HTTP 400 because the prompt omitted the literal word
JSON required by the provider's JSON response mode; reservations were released,
and those rejections cost $0.

The final configuration includes exactly three transparent whole-utterance
vetoes learned from DEV failures, applied to selected canonical names:

- `Clause` when the base contains `agreement`, `contract`, or `query`.
- `Provider` when `about` is followed by `service`.
- `useState` when the base contains `state preferences`.

A veto retains the affected base span even if the model selects a project name.
These are conservative hand-built heuristics, not a universal semantic model.
They may suppress a legitimate identifier in an utterance containing those
ordinary-language cues. v3 DEV required **25 context-only and 26 biased vetoes**;
the improvement depends materially on these guards. The model can still make
wrong in-range choices outside these rules. Preserved unrelated ASR errors mean
perfect identifier accuracy cannot imply perfect WER.

## Frozen held-out results

The frozen configuration was recorded at **2026-10-12T15:51:38.294320Z**, after
DEV v3 finished. `freeze.json` records the exact 69 held-out clean IDs (54
negatives, 15 positives), source/config/prompt hashes and DEV report hash. The
test stage rejects changed frozen code/config/data before making calls. No
configuration was tuned after this freeze.

| Held-out method | Negative insertion clips | Positive hits / TermAcc | TermFA total / per clip | Micro WER |
|---|---:|---:|---:|---:|
| Base unhinted ASR | 0/54 (0%) | 0/15 (0%) | 0 / 0.0000 | 6.838% |
| Project-biased ASR | 17/54 (31.481%) | 15/15 (100%) | 17 / 0.2464 | 7.692% |
| Context-only Rich + resolver | 3/54 (5.556%) | 12/15 (80%) | 6 / 0.0870 | 4.701% |
| Biased Rich + resolver | 7/54 (12.963%) | 12/15 (80%) | 10 / 0.1449 | 6.410% |

Each affected negative had one false term. TermFA totals include positive
clips: both resolver variants inserted three wrong `Provider` terms on positive
`AuthProvider` references, explaining the difference between total TermFA and
negative insertion counts. The fixed inventory yielded **zero returned
unexpected terms outside offered choices** for both resolvers. This guard does
not prevent choosing a wrong offered term.

The context-only resolver reduced insertion clips by 14/54 (25.926 percentage
points) relative to hinted ASR, but lost 3/15 positive hits. Relative to the
unhinted base it gained 12 target hits and introduced three negative insertion
clips. Bias support produced four additional negative insertion clips with no
positive-hit improvement. There is no basis to claim the biased resolver is
better, or that either resolver is insertion-free or production-safe.

Held-out failures were retained without subsequent tuning:

- Context-only: two ordinary payment/repair clauses became `Clause`, and one
  ordinary rich-text description became `Rich`.
- Biased: the same two `Clause` insertions, three `Rich` insertions, and two
  ordinary state-record/assistance requests changed to `useState`.
- Both missed `AuthProvider` in three utterances heard as `off provider` or
  `off the provider`; greedy lexical proposal selection favored the shorter
  exact `provider` span. **Historical factual correction (2026-10-12):** the
  original frozen `v3/test-rows.jsonl` offers indices 0 `provider`, 1 `Provider`,
  2 `AuthProvider`, and 3 `auth provider` on all six method rows for these three
  clips. GPT-4.1-mini chose index 1, despite the available target at index 2.
  This is a choice failure plus span-alignment limitation: choosing
  `AuthProvider` could recover target presence, but the preceding `off` / `off
  the` remains outside the editable range. Hinted ASR had the correct target.
  These lexical candidates provide no recognized acoustic-phone evidence.

The same factual audit confirms all **30 positive TEST inventories** (15 clips,
two methods) offer their target spelling. Target absence did not explain these
misses. `Update U-State inside the search component` has a context-only slot
covering just `State`; its selected output is `Update U-useState inside the
search component`. The bounded presence scorer counts a `useState` target hit,
while WER records one error out of six reference words. The original biased
output is `useState U-useState inside the search component`, with a target hit
and two word errors. Thus 12/15 TermAcc does not imply 12 fully repaired
sentences. Frozen prompts, rows, metrics and reported totals are unchanged;
the evidence is also recorded in `RESOLVER_COMPAT.md` and
`D:/contextvoice-data/runs/resolver-compat/historical-checks.json`.

All 138 held-out resolver responses passed strict schema validation. **None
of the three DEV-derived veto patterns fired on held-out outputs**: their
excellent DEV effect did not establish broad ordinary-language coverage. The
remaining errors demonstrate that unsupported capitalization and lexical
span alignment remain unresolved. No further prompt/guard tuning or new
held-out inference was performed.

Held-out paid calls: 69 per resolver variant. Context-only cost **$0.03214240**,
median client latency **983.8 ms**, range **835.6–2,147.1 ms**. Biased cost
**$0.02908080**, median **970.1 ms**, range **828.5–2,860.4 ms**. Total held-out
cost **$0.06122320**. Latencies are original fresh resolver client calls, with
saved ASR excluded; no cached-call latency or ASR timing is presented as a new
end-to-end measurement.

Whole experiment: **462 successful paid calls**, two rejected unbilled calls,
**$0.19169240** settled on tag `resolver-controls`, with no unresolved
reservations. The original resolver fixture spend is a separate tag and is not
included. An independent offline audit reconciles all 948 scored method rows
(three DEV versions plus frozen test), recomputes shared metrics, verifies
the freeze against current sources, checks candidate-only reconstruction/veto
decisions, and reconciles row costs/call counts to the ledger.
Audit: `D:/contextvoice-data/runs/resolver-controls/audit.json`.
Frozen artifact SHA256:
`f906a31af1798f55981c99c3db00695b4e0754528d00e9d5b023327a9c802317`.
Held-out rows SHA256:
`c4d58a14d70f309a50a87b93ea72d304013a064ddf87ab0e79ee8384ca56dbb7`.

## Scoring and provenance

References/target labels are only used by the shared `score_text` scorer, after
the model call. Neither candidate building nor prompt construction accepts a
reference argument. Each persisted inference row includes its actual JSON
prompt data and request hash, raw response, chosen indices, vetoes, usage,
cost, latency, returned model and unhinted/hinted source hypotheses. This makes
reference isolation and candidate constraints reviewable.

Every method uses the same 16-term project+garden inventory, including baselines.
TermAcc is exact, bounded, case-sensitive target spelling; TermFA counts
distinct inventory terms present in the hypothesis but absent from its
reference. WER is micro-aggregated normalized word edit distance using the shared
scorer. Capitalizing a normal `clause` as `Clause` can incur TermFA with zero
additional normalized WER, so both metrics matter. Negative insertion rate is
the fraction of negative clips with any false term. Positive hits count positive
clips with every target present. Returned unexpected terms additionally audit
new canonical inventory terms outside offered choices; this differs from a
wrong offered candidate, which is still counted in TermFA.

Reports are under `D:/contextvoice-data/runs/resolver-controls/`:

- Initial failed DEV: `dev-report.json`, `dev-rows.jsonl`.
- Revised failed DEV: `v2/dev-report.json`, `v2/dev-rows.jsonl`.
- Final: `v3/config.json`, `v3/freeze.json`, `v3/dev-report.json`,
  `v3/test-report.json`, `v3/{dev,test}-rows.jsonl`.
- Frequent status: root `progress.md`, then `v3/progress.md`.

Each report records exact selected IDs, manifest/metadata/context/provenance and
prediction hashes, original ASR report/model hash, resolver/shared client/scorer
source hashes, prompt SHA256, config and Git commit. Per-row audio SHA256 values
come from the validated source metadata. Original ASR model SHA256:
`1a5afae06a4db91c975c9a9d78be5cc110ee4ea022ad57d55492e4550e936b2a`.

Latency values are the **original fresh resolver client calls**, including
pricing/ledger waits and HTTP. They exclude original saved ASR decoding and
cannot be labeled fresh end-to-end latency. Resume explicitly marks reused saved
calls; original latencies keep that scope. Exact per-call values are in row
JSONL. There are no synthesized latencies for no-call or baseline rows.

## Running and verification

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\resolver-controls\src'
$env:PYTHONPYCACHEPREFIX='D:\contextvoice-data\runs\resolver-controls\pycache'
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe -m pytest tests/resolve -q -p no:cacheprovider
# Final verification also ran in the completed shared environment:
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/resolve -q -p no:cacheprovider
& D:\contextvoice-data\venv\Scripts\python.exe scripts/resolve_controls_audit.py
# Reproducing inference may incur new spend. Existing v3 output resumes exact saved calls.
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/resolve_controls.py test --output D:/contextvoice-data/runs/resolver-controls/v3
# For a new experiment use a fresh D: output directory, run dev, freeze, then test.
```

**58 offline tests passed**, without network or GPU. Added meaningful coverage
for byte-exact base preservation, candidate-only reconstruction, ordinary lexical
options, canonical-term overlap protection, malicious/unbounded decision schema,
vetoes and configurable veto disabling, no-call/Ollama rejection, isolated tag
budgets, micro-WER/fixed inventory, original saved latency accounting, and refusal
to reopen DEV or change held-out frozen sources. Original resolver defaults/tests
remain intact. No new dependencies or shared-file change requests.
