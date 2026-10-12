# Cached resolver framing compatibility diagnostic

Worker `resolver-compat`, branch `w/resolver-compat`. All work is offline and
uses the exact resolver-models response cache. Original prompts, candidate
inventories, frozen parser, vetoes, scores and result files remain unchanged.
This is a new research method on previously exposed DEV/TEST, not a blind
holdout or a relabeling of the original study. No model calls are planned.

## DEV-derived repair protocol, recorded before TEST replay

The worker-owned `scripts/resolve_compat_replay.py` adapter only normalizes
response framing. It accepts one complete terminal JSON object, optionally
inside a bare or `json` Markdown fence, with optional preceding prose. An
unfenced object must begin on its own line. Prefix prose supplies no choices:
free-text option mapping, string-to-index conversion, guessed missing entries,
and new canonical spellings are forbidden.

Competing object braces, multiple/incomplete fences, trailing prose, partial
JSON, duplicate keys, nonfinite values, extra keys, wrong slot cardinality,
booleans, nonintegers and out-of-range indices fail closed to the base. Input
response length and reconstructed output bounds match the frozen validator.
Normalized JSON is replayed through that unchanged validator and its three
DEV-derived vetoes. Reconstruction must use exactly the frozen ranges and
offered candidate strings, preserving every gap byte-for-byte. An additional
research check rejects any change to the sequence of explicit negation tokens
(`no`, `not`, `never`, `neither`, `nor`, `without`, and `n't` contractions).
It does not claim to prove general semantic preservation.

`prepare` replays only DEV, then writes an immutable repair plan under
`D:/contextvoice-data/runs/resolver-compat/repair-plan.json`. The plan records
DEV measurements, timestamp, Git commit, normalized source hashes, cache/data
hashes and the protocol above. Reading the TEST file bytes to hash them does
not inspect TEST responses or tune the method. `test` requires this plan and
unchanged sources/cache/DEV report, and refuses to overwrite an existing TEST
diagnostic. `verify` replays into a separate directory and compares outputs.
No TEST-dependent revisions are permitted after preparation.

## Evidence boundary

The shared client requested JSON object mode at temperature zero with a
256-token output limit. Its cached `raw` field is the returned message content,
not the complete HTTP/provider response envelope. Saved usage includes token
counts, model ID, cost and reasoning-token details; provider identity,
`finish_reason`, response headers and other message fields were not retained.
Prose preceding a complete JSON object establishes a framing mismatch. Using
all 256 tokens with no complete JSON object is consistent with an output cap
interrupting the response, but a missing finish reason prevents a definitive
provider truncation claim. No inference about hidden reasoning settings or
provider-side schema enforcement follows from this cache.

## Recorded protocol and measured response frames

Code/protocol commit: `d820d06`. Repair plan prepared at
`2026-10-12T18:00:42.017396+00:00`, before TEST diagnostic output at
`2026-10-12T18:00:55.016434+00:00`. Plan SHA256:
`9fe72fc543b8db965890f714bd0d220caddc4ff7bfffad2f1d2379eb0a99f5e3`.
Preparation used DEV response syntax only; TEST inputs were byte-hashed.

The actual cached Sonnet content frames explain the strict failures:

- DEV: 106 calls plus six no-call clips. Three whole-response JSON objects
  passed originally. Of the 103 original schema failures, 41 contain prose
  followed by a complete fenced choices object and 20 contain prose followed
  by a complete unfenced object. The adapter therefore accepts 64 responses
  including the three original successes. It rejects 32 responses without a
  terminal object, eight with incomplete fences, and two with incomplete JSON.
  All 42 rejected responses use 256 completion tokens. Three of the incomplete
  fences contain a complete object but lack the closing fence, so they remain
  failures. Forty-five DEV calls reached the output cap overall.
- TEST: all 138 calls failed the original whole-response parser. Fifty-seven
  contain prose plus a complete fenced object and 17 contain prose plus a
  complete unfenced object. The adapter accepts these 74. It rejects 56 without
  a terminal object and eight with incomplete fences. All 64 rejections use
  256 completion tokens; four have complete JSON but no closing fence. Of 72
  cap-reaching responses, eight still have complete accepted frames, so reaching
  the cap alone is not a reason to label a response truncated or invalid.

No complete recoverable frame failed cardinality, index bounds or choices
schema; no cached reasoning-token count was nonzero (244 calls report zero).
The three frozen DEV schema successes selected option zero. Every frozen
Sonnet output still equals the base, including its existing DEV target hits.
Thus the original zero TEST target recall is explained by response-contract
failure and fallback, not established semantic inability.

Concrete cached examples: DEV `controls-v1-weather-00-clean` / Context has
1,055 response characters and 235 completion tokens, with prose preceding the
terminal `{"choices":[0]}`. Its Biased row has 1,123 characters and 250 tokens,
with the same object in a complete JSON fence. TEST
`controls-v1-contract-00-clean` / Context has 1,192 characters and 256 tokens,
but a complete fenced `{"choices":[0]}` and is recoverable. TEST
`controls-v1-format-00-clean` / Context has 1,134 characters and 256 tokens,
ends with that object inside an unclosed fence, and is conservatively rejected.
Original response content is retained in the inherited cache; per-frame hashes,
token counts and classification are in `{dev,test}-frames.json`.

## New diagnostic reconstruction measurements

All denominators retain failed/no-call rows. Metrics use the unchanged shared
scorer, frozen references and 16-term inventory. The new method changes only
Sonnet framing; DeepSeek's 250 original rows are replay-verified unchanged.

- DEV Context: 8/10 target hits, 0/46 negative insertion clips, total FA 0,
  micro WER 19/387 = **4.910%**; 32 accepted frames, 21 fallbacks, three
  no-call clips. Eight outputs differ from frozen Sonnet base outputs.
- DEV Biased: 7/10 target hits, 0/46 negative insertion clips, total FA 0,
  micro WER 20/387 = **5.168%**; 32 accepted frames, 21 fallbacks, three
  no-call clips. Seven outputs differ from frozen Sonnet base outputs.
- Exposed TEST Context: 6/15 target hits, 0/54 negative insertion clips,
  **total FA 2**, micro WER 25/468 = **5.342%**; 38 accepted frames and 31
  fallbacks. Eight outputs differ from frozen Sonnet base outputs.
- Exposed TEST Biased: 4/15 target hits, 0/54 negative insertion clips,
  **total FA 1**, micro WER 26/468 = **5.556%**; 36 accepted frames and 33
  fallbacks. Five outputs differ from frozen Sonnet base outputs.

No replay invoked a DEV veto or the extra negation check. The remaining false
terms are `Provider` on positive `AuthProvider` clips, so zero negative
insertions does not mean zero FA. Context recovers one `useState` presence hit
as `Update U-useState inside the settings component`; that remains a WER error.
Context also selects `AuthProvider` in `move off the provider ...`, yielding
`move off the AuthProvider ...`: target presence improves, but the phrase
remains incompletely repaired. No strings were inferred from response prose.

The repaired method does not establish improved generalization or outperform
original GPT-4.1-mini's 12/15 TEST recall. Fallback-heavy zero negative
insertion counts mix successful ordinary selections and unavailable choices.
The data are clean synthetic Kokoro clips with saved Whisper tiny.en CPU text;
there is no human/audio/acoustic validation or fresh inference latency here.
Original costs, request IDs and latencies are retained as provenance and are
not represented as new measurement or new spend.

Artifacts under `D:/contextvoice-data/runs/resolver-compat/`:
`repair-plan.json`, `{dev,test}-compat-report.json`,
`{dev,test}-compat-rows.jsonl`, `{dev,test}-frames.json`,
`historical-checks.json`, and `offline-verification/`.
TEST diagnostic rows SHA256:
`1a2a0b837313b05fb4274a6c8595426b23cbff88055f36d8ad0a7fb45fec5088`.
The historical audit verifies six original auth misses selected `Provider`
while `AuthProvider` was offered at index 2, all 30 positive inventories offer
their targets, and the original `U-useState` bounded-hit/WER discrepancy.

## Reproduction

```powershell
$env:PYTHONPATH='C:/Users/senni/contextvoice-wt/resolver-compat/src'
$env:PYTHONPYCACHEPREFIX='D:/contextvoice-data/runs/resolver-compat/pycache'
$env:TEMP='D:/contextvoice-data/runs/resolver-compat'
$env:TMP=$env:TEMP
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_compat_replay.py prepare
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_compat_replay.py test
& D:/contextvoice-data/venv/Scripts/python.exe scripts/resolve_compat_replay.py verify
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/resolver_compat -q -p no:cacheprovider --basetemp=D:/contextvoice-data/runs/resolver-compat/pytest-final
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check scripts/resolve_compat_*.py tests/resolver_compat --no-cache
```

New dependencies: none. Shared-source change requests: none. Additional spend:
$0. All run/cache/temp artifacts stay on D:. No GPU, ASR, Ollama, downloads,
environment synchronization or package installation.

Final checks after rebasing onto local `main` (`4ab1adc`): **122 offline tests
passed** (39 worker tests plus 83 inherited resolver/model-audit tests), scoped
Ruff passed, and `verify` reproduced all **500 original response rows and 250
Sonnet compatibility rows**, with zero paid calls. Combined test command uses
`tests/resolver_compat tests/resolver_models tests/resolve`. The branch retains
the inherited resolver-models commits and imports their frozen-cache audit
helpers; integrate that dependency before cherry-picking only this worker's
commits. No inherited source was edited by this worker.
