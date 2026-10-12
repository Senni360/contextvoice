# Independent report audit — final 20:45 capture

Worker: `review-report`, branch `w/review-report`. This review reads the report owner's
worktree and saved D: artifacts; it does not modify `REPORT.md` or its inventory.
The final independent capture ran **2026-10-12, 20:45:15–20:45:44 CEST** against
the available report-owner draft and D: artifacts. It independently rescored
**109 baseline groups/16,181 successful saved rows**, 103 decoder groups, 18 fusion
groups, 16 resolver groups and four framing-compatibility groups. All saved metric
and summary comparisons agree. All captured baseline table counts/FA/timing cells
agree; the inventory has **zero fingerprint mismatches and zero missing table rows**.
No read instability was detected. Repeated variants are outcomes, not distinct
acoustic trials, and quality/latency are never pooled across backends or scopes.

Final artifact: `D:/contextvoice-data/runs/review-report/audit-final-2045.json`, SHA256
`ad44558bfd42f925b6206e6a7b7101a786bef4fe0abd820cae8d3c238ef87317`.
Captured `REPORT.md` SHA256:
`e540643ce9af449d9c2c45d782e65f51aea4a7e268300c7079330af8e9c43497`;
captured evidence SHA256:
`8d08a67f88000acdf21c8d42df7692feba182c4ca6926614628c2bfb4b418e4c`.
Both draft documents remain mutable through the owner's **20:50** refresh, after
this worker's authorized **20:48** handoff. That later publication is not certified
by this capture. Neither sprint completion nor production acceptance is established.
The **20:47 postcapture check detected a new REPORT.md revision** (SHA256
`d9688afbc54f51623f96db8c5b0ed790807b856880324d10fa24bab0d564773a`);
the evidence Markdown still matched the captured hash. That new report revision
is explicitly moving/outside this numerical capture; see `postcapture-check.json`.

The one-second bounded locked ledger snapshot at **20:45:43** independently nets
**$2.2564974144400014**, including zero unresolved reservations; resolver-models
is **$1.84768057944** and decoder-controls **$0.0240312**. This agrees with the root's
authoritative snapshot and never adds cached response costs twice. Review spend is $0.

All material early correction requests are addressed in the available draft,
including deterministic-versus-LLM scope and net FA reduction (13 removed/one new).
One minor wording request remains: describe the standin's **100-term cap** rather
than implying all ten inventories have exactly 100 terms (actual counts 26 or100).
Numerical coverage is correct. Mic/paste and unseen human dictation remain unverified;
full Whisper human measurement remains absent, with its interrupted 32-row subset
retained. Historical review rounds and supporting checks follow.

The owner's **19:53 draft addresses requests 1–3 and refreshes authoritative spend**.
Independent paired-row recomputation also verifies the complete production DEV hint
cohort: disjoint 128+292 =420 IDs, identical paired audio/context identities and ASR
config/source/packages, 169/741 hits, FA 188 (53 new/135 retained/82 removed),
WER 1417/4023, fresh p50/p95 393.22/495.88 ms from 420 samples. The full configs differ
only in inactive phone/fusion settings. Production holdout conditional recovery 45/140
is confirmed separately from full-denominator 52/234. Final refresh remains open.

The **19:59 pass** covers 93 baseline groups/15,239 successful saved rows with zero
metric/summary discrepancies or existing-table timing/FA discrepancies. It finds
eight newly appeared rows not yet in the captured inventory, including completed
Parakeet171 quality: standin 14→136/234, FA 3→16, WER 839→625/1603; production 14→48/234,
FA 92→99, WER 839→778/1603. Aliases and fusion agree. Original 22→129 is specifically
Whisper and must retain that backend label. A cumulative Whisper DEV420 artifact
was still running at capture. The full-human cache audit additionally reproduces
all 400 cache key hashes, all 400 payload hashes and all 400 cached/plain text matches.

At **20:21**, the audit covers 109 baseline groups/16,181 successful saved rows.
It additionally preserves raw partial logs omitted from producer summaries: original
production hints 128 rows (subsequently completed in the verified 420-row pairing),
an old pilot hint attempt with one success/five failures/six attempts of 21 planned,
and interrupted Whisper public acoustics with 32 LibriSpeech rows of 240 planned,
WER 27/894 and no targets. Full Whisper human evaluation remains unmeasured.
The root's authoritative spend snapshot at **20:18** is $2.2564974144400014; the
independent bounded locked snapshot at 20:21 agrees, with zero unresolved reservations.
The report owner's final 20:50 refresh is later than this worker's authorized 20:48
delivery; the final handoff will identify any moving sources instead of certifying
that later publication.

## Ranked refresh requests sent to the lead (review history)

1. **P1 — completed production evidence versus pending prose.** The 19:31 report
   calls production hints/holdout pending. The completed matched holdout has 171
   rows in each variant: production plain 22/234 targets, FA81, WER815/1603;
   aliases and fusion 52/234, FA85, WER765/1603; hints 25/234, FA101, WER729/1603.
   Standin aliases remain a separate 129/234 result. Newly completed hints plus
   aliases/fusion yield standin 121/234, FA11, WER528/1603 and production 48/234,
   FA104, WER694/1603. Keep the full 234-target denominator, paired context view,
   cache scope and synthetic holdout limitations visible. The production DEV hint
   completion was initially partial; do not promote its interim counts to DEV420.
2. **P1 — resolver model outcomes need distinct interpretation.** Saved TEST rows
   for Claude Sonnet 4.5 both inventories are 69/69 invalid-response base fallback:
   0/15 targets, FA0, WER32/468. This is preservation, not semantic success.
   DeepSeek v3.2 context-only gives 4/15, FA0, WER32/468; bias-supported gives
   6/15, FA0, WER28/468. Earlier resolver-control 12/15 results remain separately
   attributed. These controls TEST examples were previously exposed.
3. **P2 — full-human completion and execution provenance.**
   `READY_PUBLIC_HUMAN_FULL.json` is ready and its report hash matches. The 400
   human records/800 variant outcomes are an independent audit of exact saved
   producer caches. The artifact's explicit `verified_exact_cache_replay` execution
   overrides its stale `settings.cache_mode=fresh_cpu_inference`; there is no new
   independent 400-row acoustic trial or evidence that every original row was warm.
4. **P2 — inventory freshness and accounting.** Early inventory snapshots missed
   newly appeared cumulative/hint rows and several moving fingerprints. The 19:48
   inventory reconciled the 71 baseline groups then present. A new Parakeet DEV420
   artifact was still changing and must retain partial/error coverage. The report's
   $1.17412152 at 19:17 is historical. At 19:46:36, a bounded locked ledger read
   independently netted $2.25649741444 globally, $1.84768057944 for resolver-models,
   with zero unresolved reservations. This recomputes ledger deltas; it is not an
   invocation of `spent_usd()`. Final authoritative accounting remains lead-owned.
5. **P3 — context cap wording.** Production has 500 terms/repo. The standin cap is
   100, but actual inventories contain 26 or 100 terms; call it a cap rather than
   claiming every repo has exactly 100 terms. Raw cross-inventory FA differences
   cannot establish additional insertions.

## Independently reproduced measurements

### Matched decoder update received at 20:24

Independent source-text scoring reproduces the frozen matched 171-row **Whisper,
standin-context, synthetic** comparison with `openai/gpt-4.1-mini`:

| Method | Target hits | False terms | Micro WER errors/words |
|---|---:|---:|---:|
| Raw ASR | 22/234 | 8 | 815/1603 |
| Deterministic conservative aliases | 129/234 | 18 | 636/1603 |
| Common candidates, no-phone LLM | 140/234 | 32 | 602/1603 |
| Same common candidates, recognized-phone LLM | 136/234 | 20 | 620/1603 |

Relative to aliases, the phone LLM gains seven targets, adds two false terms and
removes 16 word errors. Relative to the **matched no-phone LLM**, it loses four
targets, removes 12 false terms and adds 18 word errors. This is a selection
tradeoff with no overall matched accuracy win. Earlier statements of zero phone
increment apply to **deterministic fusion**, not every LLM route. A concrete table
and wording correction was sent to the lead; the report owner's document is not
edited by this review worker.

All 350 common-inventory hashes and 700 acoustic cache file/key/payload/audio/null
context checks match. Direct/app predictions agree on all 350 rows. Final-source
offline replay matches all 240 held-out rows across six methods. The coding routes
differ on 16 rows: phone has zero unique extra recoveries, no-phone four. Against
no-phone, phone retains 19 false terms, removes 13 and adds one new term (net -12).
Against aliases, it retains 18 and adds two new terms. Original freeze hash matches
all reports and held-out IDs have zero intersection with DEV IDs.

The research coverage gate is 5%, selected on DEV64 plus 46 negatives before TEST;
the production 50% gate is unchanged. Both routes use the same initial candidate
inventory, but prompts and admissibility gating differ, so this does not separately
identify a causal prompt-versus-phone effect. Controls69 give every method 9/15,
FA0 and WER14/468, including zero insertion on 54 negatives. The phone route
abstains on all 69 controls; no-phone makes one request. These negatives do not
establish selection safety when acoustic alternatives admit model calls.

Original client p50/p95 is 3509.19/14648.85 ms for no-phone (n73) and
1790.76/4520.73 for phone (n9). Cached app stage medians 8.20/8.61 ms (n171) remain
separate; historical ASR and stage medians are never added. Source costs belong
to the existing $0.0240312 decoder-controls ledger tag, not new review spend.

### Framing compatibility replay

Independent rescoring and rows/frame hash checks reproduce DEV56 context 8/10,
FA0, WER19/387 and biased 7/10, FA0, WER20/387. Exposed TEST69 context gives
6/15, FA2, WER25/468; biased gives 4/15, FA1, WER26/468. New calls and spend are
zero; current replay latency is unmeasured. This DEV-derived framing repair is
a separate exposed-data diagnostic. Original Sonnet TEST schema failures and
0/15 outputs remain attributed to the unchanged original frozen method.

The first pass independently rescored 71 baseline groups/7,742 successful rows,
with zero saved-metric or summary discrepancies. Later passes also checked 85
decoder groups, 18 fusion groups, 16 resolver groups and the 400-record human cache
audit, with zero arithmetic discrepancies. These counts describe saved outcomes,
not distinct acoustic trials; repeated rows/variants are not pooled for quality.
Legacy rows without complete context inventories retain FA-unverified status.

The standin frozen171 result independently reproduces ASR22/234 → aliases and
phones129/234, WER815/1603 →636/1603, FA8→18. The final FA comprises 10 new and eight
retained terms, zero removed. An independent identifier-boundary classifier finds
**107 orthographic target gains, zero lost targets**, zero phone/no-phone text
differences and zero accepted acoustic spans. Numeric and released-catalog file
hashes match the published freezes; all ten catalog context hashes match.

The human cache audit reproduces LibriSpeech240 WER167/5560 and AMI160 WER276/3400.
AMI strict accuracy is 0/201, casefold lexical accuracy198/201; strict FA0 and lexical
FA1 are different measurements. Conservative aliases change zero of 400 texts.
All 400 cached file hashes match the scored artifact, as do report/marker,
plan/report and scored/report hashes.

The 600-request manifest contains 985 targets selected from the standin view;
production context covers558/985, with missing targets across285 rows. Saved native
transport membership independently totals top64 standin522/985 and production109/985,
versus requested757/985 and184/985. Top16 transports213/985 and46/985. This review
checks saved native diagnostics, membership and fingerprints; it does not load a
tokenizer or regenerate BPE transport.

Actual partial Whisper HTTP has eight retained successful requests, three of12
targets, FA7 and WER30/84. All-request p50/p95 is417.64/14932.37 ms (n8), including
first model use22088.16 ms. Steady p50/p95 is409.44/1285.26 (n7), six of seven below
1500 ms; pairing each request with its own precollection yields2610.71/12907.15.
Fusion changes two of eight outputs. Parakeet retains zero successful requests:
quality and percentiles are unmeasured; its null native snapshot does not prove
direct native unloading. Retained-session diagnostics remain separate from HTTP.

## Reproduction and limits

```powershell
Set-Location C:/Users/senni/contextvoice-wt/review-report
$env:PYTHONPATH = "$PWD/src"
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:TEMP = 'D:/contextvoice-data/runs/review-report/temp'
$env:TMP = $env:TEMP
& D:/contextvoice-data/venv/Scripts/python.exe scripts/report_review_audit.py `
  --output D:/contextvoice-data/runs/review-report/audit-refresh.json
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/report_review -q `
  -p no:cacheprovider --basetemp D:/contextvoice-data/runs/review-report/pytest-refresh
& D:/contextvoice-data/venv/Scripts/python.exe -m ruff check --no-cache `
  scripts/report_review_audit.py tests/report_review
```

Fifteen offline tests passed; Ruff passed after formatting. No dependencies added,
shared files changed, GPU/model/paid/network/install calls made, or secrets read.
Spend: **$0**. Only owned review paths are edited; all generated audit/test/temp files
are under `D:/contextvoice-data/runs/review-report`.

The script implements metrics independently using Unicode literal boundaries and
word edit distance. WER is micro errors/reference words. Percentiles interpolate
only actual finite samples; fresh walls, current replay walls and unique historical
client calls are separate. No medians or percentiles of different stages are added.
Ledger acquisition waits at most one second and releases before parsing. Fingerprints
retain the first hash and flag changes across reads. Multi-file reads are sequential,
not atomic; an active producer can require another final refresh. No TEST transcript
examples are exported or sent to tuning workers. No manual microphone, paste,
unseen human dictation or production acceptance measurement is added by this audit.
