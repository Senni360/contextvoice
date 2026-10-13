# Wildcard round 2: fresh validation and lazy product API

**The original frozen single-hypothesis Sol policy validates on fresh sources:
225/237 targets (94.94%), FA4, WER192/4904 (3.92%).** It needs raw Whisper and
preceding-caption context, with no Parakeet, beam alternatives or acoustic verifier.
Every one of 219 hard clips and 20 controls succeeds. Controls retain24/24 targets
but acquire FA1 and4/437 word errors. Strong target recovery is not insertion-free
ordinary dictation; keep the product mode explicit and opt-in.

Main was merged into this worktree, then acoustic branch `2f96823` was merged.
No shared CLI/pipeline, types, config, util, llm, or dependency files were edited
by this worker. Root owns integration. API first committed `0014ace`, then
`ce83aef` and `166216c` extend it compatibly. See [API contract](wildcard-api.md).

## Fresh technical holdout

Four new MIT performance lectures, three new lecturers; original TEST split
predates mining. Dataset `s2-hard-human-fresh-performance-v1`:219 hard clips,
237 lexical missing targets, plus20 zero-WER controls/24 targets. References are
publisher captions, not independently listened gold. Local-ASR-error conditioning
means raw0/237 is deliberate; do not call these numbers population accuracy.

| Method | Hits/237 | FA | WER errors/4904 | Controls |
|---|---:|---:|---:|---|
| Raw Whisper |0|3|553 (11.28%)|24/24, FA0, WER0/437|
| Local acoustic |139|14|385 (7.85%)|24/24, FA1, WER2/437|
| Gemini audio |172|6 observed; overall unknown|658 (13.42%)|Unmeasured|
| **Frozen full Sol text correction** |**225**|**4**|**192 (3.92%)**|**24/24, FA1, WER4/437**|
| DEV-selected fast Flash span correction |161|4|356 (7.26%)|24/24, FA1, WER10/437|
| Sol then frozen acoustic augmentation |225|5|192 (3.92%)|24/24, FA1, WER4/437|

Cloud has218 successes/1 failure; its failed audio output contributes deletion
WER and zero hits, with unknown FA. Sol has219/219 hard successes. Fast spans
has one line-count/schema fallback, which keeps raw and stays in all denominators.
The FA inventory is fixed and complete for every local/text output, including
fallbacks. The audit independently reproduces raw/acoustic/Gemini baseline numbers.

Validation uses the exact round-1 `SYSTEM`, `SCHEMA`, weighted top64 context terms,
summary1500 characters, last4500 characters of complete preceding snippets, temperature0,
low reasoning and max_tokens2048. Every fresh input message was compared against
the immutable round-1 builder before any call. Only the shared accounting cap rose
to$3.50 and the updated main client was imported. No request includes reference,
target/miss labels, source speaker identity or newly collected context. No TEST retry.

## Speed experiments: DEV then one selected TEST

Balanced DEV55 hard clips/66 targets,987 reference words, plus ten controls.
Two faster current text models were compared: GPT-6 Luna and Gemini3.8 Flash.
Full arms share the original prompt/schema. Span arms append the fixed excerpt
protocol and keep the same single-string response schema. Span selection is
reference-free: standard code suggestions plus content-word probability<.75,
two neighboring words per window, merge overlaps, max16 windows. Short context
uses32 weighted terms,350 summary characters and600 prior-text characters.
Text outside windows is preserved exactly; mismatched output line counts keep raw.

| DEV method | Hits/66 | FA | WER errors/987 | Request mean/p50/p95 seconds | Control word errors/213 |
|---|---:|---:|---:|---|---:|
| Full Sol, round1 |33|10|146|Old request-only timing unavailable|0|
| Luna full |23|9|171|1.950/1.359/3.997;55 calls|4|
| Flash full |26|10|159|2.407/2.188/3.508;55 calls|1|
| Sol short spans |24|10|159|3.356/3.142/5.585;49 calls|0|
| Luna short spans |19|9|165|3.356/3.238/5.999;49 calls|0|
| **Flash short spans** |**27**|**7**|162|2.651/1.997/3.771;49 calls|1|

Flash spans gives the best fast-arm DEV hits−2FA (13, versus full Flash6/Luna5)
and lower all-clip client time than full Flash. It freezes before its sole fresh
TEST evaluation. Luna spans has three malformed line-count fallbacks and loses
accuracy; Sol spans also loses accuracy without a useful speed win. Killing those
arms avoids manufacturing a TEST-selected fast configuration.

Fresh hard-set Sol client mean/p50/p95 is **3.032/2.891/4.761 s**; actual HTTP
request incl network is **2.600/2.450/3.557 s**. Flash spans client is
**2.157/1.931/2.843 s**; request among202 dispatched hard clips is
**2.051/1.681/2.537 s**. Seventeen hard clips have no selected uncertainty and skip
LLM. Flash gives up64 recovered targets for .875 s lower average client time.
It does not meet a1.5 s hotkey target. Sol itself improves over the original5 s
recorded client scope, but dataset/load/client changes prevent attributing that
entire difference to the new ledger behavior.

These are text resolver stages, excluding saved ASR, audio/context loading and
product delivery. Four concurrent worker requests per run, with overlapping DEV
runs, are not a fresh hotkey E2E measurement. Request time includes network and
provider behavior; it is not intrinsic model compute. Updated `llm.chat` supplies
safe request/provider/service-tier fields; unavailable fields remain None.

## Acoustic stacking: neither composition improves Sol

**Evidence before generation:** use original-offset candidate spelling, frozen
compatibility and written-form mean teacher-forced delta. Reference/target labels,
rewrites and silence diagnostics are removed. Scores include Whisper's language
prior and are not calibrated probabilities. Balanced DEV is32/66, FA11,
WER152/987, worse than Sol33/66 FA10 WER146/987. Do not promote this stack to TEST.
Unchanged requests without acoustic evidence reuse exact prior Sol outputs;
37 new calls are measured. Reused rows have unmeasured timing sentinels and are
not treated as fresh end-to-end speed evidence.

Two earlier DEV collector attempts were interrupted by cache-list handling and
legacy-row logging issues. Their incomplete rows/logs and paid spend are preserved.
No old paid call was retried. The later mean-only evidence experiment uses a
different payload, preflights all requests, and reuses unchanged baseline prompts.
Offline tests now cover both cache shapes and legacy-row reuse. These interrupted
jobs do not contribute headline quality evidence; their spend remains in the cap.

**Verification after generation:** replay the frozen `AcousticResult.apply(gen)`
contract over real cached audio scores for all239 fresh hard/control clips. Unknown
generated transformations preserve gen:121 fallback,117 unchanged, one applied.
It gains zero targets or word errors and adds one hard-set FA (4→5). Only CPU
compatibility replay is newly timed; fresh GPU scoring/model load/E2E are unmeasured.
The root's planned optional stage has exactly this unsupported-edit fallback.
Recommendation: keep both acoustic stacks off by default for the winning Sol mode.

## Committed API and integration

`contextvoice.resolve.generative` has no script imports, model allocation, or
network request on import/construction. Explicit cloud consent is mandatory.

```python
from contextvoice.resolve.generative import resolve_generative
result = resolve_generative(
    audio, raw_transcript, actual_context, "openai/gpt-6.1-sol",
    allow_cloud=True, asr_owner=owner,
    alternatives=(), acoustic_proposals=None,
    tag="s2-x-wildcard", budget_usd=3.5,
)
corrected = result.text
```

Audio is validated but not transmitted by this text resolver. The owner supplies
genuine alternatives if explicitly desired; none are synthesized or required by
the winner. A live CUDA-owner session prevents dispatch. No owner/model pointer is
retained. Result exposes exact heard, corrected text, safe status/cost, measured
client/request durations and optional provider/tier/model metadata. Failed/schema
responses keep heard, no retry; empty input makes no call. No confidence, n-best
or ASR timing is fabricated. Existing `GenerativeResolver.resolve(raw,ctx,proposals)`
remains compatible; `make_resolver(...).__call__(rich,ctx,model=None)` supports the
root's three-argument callback and exposes metadata through `last_result`.

The root alone wires `--resolver generative`, cloud consent/model choice and any
optional post-gen acoustic flag. Recommend full Sol as the explicit research mode,
not faster spans or either stack. Default activation still needs independent
ordinary dictation acceptance and a fresh integrated latency path.

## Evidence, audit, budget

All artifacts under `D:/contextvoice-data/runs/s2-x-wildcard/round2/`:

- `fresh-frozen-sol/`:239 original frozen validation outputs/policy/summary.
- `dev-{luna,flash}-{full,spans}/`, `dev-sol-spans/`: complete DEV comparison.
- `dev-flash-spans-freeze.json`, `fresh-fast-flash-spans/`: one selected fast TEST.
- `dev-sol-acoustic-mean/`: completed before-gen DEV diagnostic.
- `fresh-sol-post-acoustic/`: frozen after-gen compatibility replay.
- `audit.json`: every completed output re-scored, every stored request compared to
  the final builder, complete baselines and accounting. **Zero metric/prompt
  mismatches.** Current API source changes after inference are additive/metadata
  only; original producer hashes remain in each policy. No output provenance is
  rewritten to pretend current source produced those calls.

Portable [scores](wildcard-round2.results.json), [API](wildcard-api.md); preserved
[round1](wildcard.md). Total tag spend **$2.1148192/$3.50**, zero unresolved
reservations. Includes round1 and interrupted DEV experiments; no budget reset.
No GPU job or model download in round2; acoustic scores are genuine producer caches.
New dependencies: none. No shared-file changes requested.

Offline verification: **118 tests pass** across wildcard/resolver/hybrid/acoustic
contracts; scoped Ruff passes. Use the shared Python/PYTHONPATH from TEAM.md.
Re-score with `scripts/wildcard_round2_audit.py` (no network/GPU). Existing test
artifacts are immutable; do not rerun paid TEST or alter freezes. Root can merge
this branch's committed API/research without changing shared defaults implicitly.
