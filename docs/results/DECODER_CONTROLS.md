# Decoder controls: frozen matched-candidate results

Measured 2026-10-12, worker `w/decoder-controls`. **Recognized phones reduce
false contextual terms on the 171 held-out coding clips, but lose target recall
and worsen WER versus the no-phone LLM route.** They do not establish an overall
accuracy win. All clips are real recorded **synthetic Kokoro audio**, not human
speech. This worker replayed independently recognized acoustic caches; it ran
no GPU, ASR, phoneme-model inference, installs, or sync.

## Frozen held-out measurements

All 171 clips have genuine native timed `large-v3-turbo` ASR and independent
CUDA/PyTorch wav2vec2-espeak phones. Shared evaluator counts are case-sensitive,
word-bounded literal targets/false context terms and normalized Unicode WER.

- ASR: **22/234 targets**, **8 false terms**, **815/1603 = 0.508422 WER**.
- Guarded lexical aliases: **129/234**, **18 false terms**,
  **636/1603 = 0.396756 WER**.
- Common shortlist + no-phone LLM: **140/234 = 0.598291**, **32 false terms**,
  **602/1603 = 0.375546 WER**.
- Same common shortlist + recognized phones + LLM:
  **136/234 = 0.581197**, **20 false terms**,
  **620/1603 = 0.386775 WER**.

Phone versus no-phone outputs differ on **16/171** rows: the phone route has
**zero unique extra target recoveries**, while no-phone has **four**. Phones
reduce false terms by 12, but still add two versus guarded aliases. Candidate
membership and phonetic plausibility do not establish semantic correctness.
Both app routes match their direct predictions on **171/171** rows. Failure
lists are empty. No held-out result selected thresholds, prompts, or models.

The same frozen policy on all **69 clean control TEST clips** gives every
method **9/15 targets**, **0 false terms**, and **14/468 = 0.029915 WER**.
This includes 15 positives and **54 negatives**: 30 ordinary and 24
near-homophone negatives, all with real paired phones/ASR. Negative WER is
**1/378**; positive WER **13/90**. No-phone LLM makes one request; phone LLM
abstains on all controls. These negatives therefore do not demonstrate model
selection safety when acoustic alternatives are actually admissible. Both app
routes match on all 69 clips. No noisy companion clips were evaluated here.

## DEV selection and independence

The calibration cohort is the lead's complete **64 full-coding DEV clips** plus
all **46 original clean DEV control negatives**, with independent contexts.
Its 115 target terms are all in the coding subset; the controls contribute 322
reference words and zero targets. Only DEV labels enter policy selection.

On the coding DEV64 positives:

- ASR: **23/115**, **5 false terms**, **250/599 WER**.
- Guarded aliases: **74/115**, **7 false terms**, **178/599 WER**.
- Common no-phone LLM: **76/115**, **7 false terms**, **174/599 WER**.
- Common phone LLM: **75/115**, **7 false terms**, **177/599 WER**.

All 46 negatives remain **0 false terms**, **6/322 WER** for both methods.
The frozen DEV110 aggregate WER is **180/921** no-phone and **183/921** phone.
The selected route has seven no-phone request rows and one phone request row;
app outputs match all 110 direct results.

Six completed DEV policies vary coverage **0.50/0.15/0.05** and distance
**0.20/0.30**, with conservative maximum ASR confidence **0.65** fixed.
Both methods must have no increased negative false terms or WER versus ASR and
aliases. Eligible policies maximize phone-LLM hits minus twice false terms,
then fewer word errors; the stricter first policy wins ties.
Selection chooses **coverage 0.05**, **distance 0.20**, phone confidence **0.55**.
This research gate was chosen for a **single extra DEV term**, not robustly
validated. Production's **0.50 coverage default is unchanged**.

The initial confidence-1 trial would query 86 rows, including 23 negatives.
After measured shared-client p50 around 30 seconds and maximum 161 seconds,
only this worker's permissive process was interrupted to leave time for the
sprint stop. Its complete first strict trial and every completed API response
remain preserved; the incomplete permissive trial is not a headline. The
bounded six-trial grid completed successfully without failures.

The immutable original freeze is `matched-frozen-dev110.json`, SHA-256
`680b9da45a137a29935fd8b181511d2862a825304e895537c9917c656d93236c`,
frozen at **19:32:58 CEST**, before first full-171 prediction access at **19:34**.
The baseline producer had independently completed its acoustic caches at
19:26:50; decoder settings did not inspect those predictions before freezing.
The independent whole-corpus context catalog was registered before TEST access.
Full-171 IDs/exact audio do not overlap DEV, and the lead's cohort excludes
pilot written/spoken overlaps. Prior pilot/control observations are known, so
this is not a wholly blind human-speech benchmark.

## Matched candidates, provenance, and safety

`matched.common_candidates` uses **ASR text, native times, and context only**,
never phones or reference-derived G2P. Both methods receive the identical
pre-filter inventory, semantic/orthographic restrictions, candidate limits,
model, tag, and budget. The phone method additionally applies recognized-phone
count, confidence, coverage, distance, and evidence in every replaced word.
The prompts describe present/absent phone evidence differently; this compares
complete methods, not a separate causal isolation of prompt wording versus gating.
Stored shortlist scores are lexical similarities, not LLM confidence.

The StageCache importer ignores old already-fused `hypothesis` fields. It reads
`row.stages.asr.key` / `row.stages.phones.key`, verifies schema 1, filename and
canonical key/payload SHA-256, null inference context, encoded-WAV identity,
native word times, pinned model/options/device/backend/implementation identity,
and real wav2vec2 provenance. Probabilities use **`prob`**, not `confidence`.
No invented phone inputs or reference pronunciations enter the experiment.
All **350** paired rows (DEV110 + coding TEST171 + control TEST69) passed
read-only source/cache/count/allowlist/common-inventory audits with no issues.
The three reports reference **8 / 82 / 1** unique original model responses.

Safety commit **`82cb330`**, already merged by the lead, preserves negation and
internal punctuation/line breaks in generated and supplied raw candidates or
abstains. All 43 independent review cases, including R8/R9 and the previously
passing 41 cases, pass with `--runxfail`; reviewer markers/files were not edited.
The handed-off `spans.py` remains unchanged. Negation protection covers the
specified English tokens/contractions, not exhaustive multilingual semantics.

A subsequent unit-driven hardening prevents missing or alternate spoken forms
from bypassing the research guard's declared ambiguous aliases. Exact,
label-independent inventory comparisons are **unchanged on all 350 rows**;
no model calls, threshold changes, or TEST-driven selection follow that fix.
A source binding preserves the original freeze and all scalar/grid evidence:
`matched-frozen-dev110-guarded-source.json`, SHA-256
`6fc384f3d8d6f5f22676e228c235cec807ee0122939c6fffee1dfcd0c41b2a97`.
The original measured reports retain their original source hashes and timings.

Rebasing adds the independently owned, unused `fusion/calibration.py` to the
source fingerprint. The final source binding is
`matched-frozen-dev110-rebased-source.json`, SHA-256
`1d813d68faf2c5e584061aea191be77d337a7111cd54b70a450f1b64f1d0187c`.
All 350 inventories remain identical; final-source offline direct/app replay
reproduces every output on all 240 held-out clips with zero fresh model calls.
This integration binding changes no frozen settings or measured predictions.

## Timing, money, artifacts, and limits

The coding TEST direct routes make **73 no-phone and 9 phone fresh LLM calls**.
Their original shared-client p50 values are **3509.192 / 1790.756 ms**,
including network and shared-ledger waiting. App replays use **73/73 and 9/9
exact cached replies**; their p50 **8.200 / 8.606 ms** is **not fresh end-to-end
latency**. Direct-stage medians **8.815 / 8.666 ms** are dominated by abstentions
and do not characterize request-conditional API speed. Historical ASR engine
p50 is **372.851 ms**. Stage medians must not be summed for an E2E claim.

Recorded tag spend: **$0.0240312 / $2**, exactly matching the sum of all **99**
completed cached response costs, including unselected/interrupted-trial
responses. Only shared `llm.chat`, `tag="decoder-controls"`, `budget_usd=2`;
the shared global guard is **$20**. No new dependencies or shared-file requests.
All outputs/caches remain on D:; the initially created Ruff cache was relocated
there, and final Ruff uses `--no-cache`. No main edits, pushes, or subagents.

All artifacts are under `D:/contextvoice-data/runs/decoder-controls/`:

- `matched-dev110/{manifest.jsonl,pairs.jsonl,cohort.json,contexts/}`: independent
  DEV110 snapshot and pre-registered context catalog.
- `coding-heldout171-pairs.jsonl`, `controls-test-pairs.jsonl`: complete verified
  held-out acoustic inputs, with corresponding importer audits.
- `matched-dev110-bounded-llm.json`: SHA-256
  `e6d25df709a67216dba9d9c0407053fa9f51ff54bdda2da673eca789252d8d13`.
- `matched-heldout171-llm-app.json`: SHA-256
  `6ac1395bd846bd355c3b97f437690c27ae2747783f788cd7aca2de9058d4924d`.
- `matched-controls69-llm-app.json`: SHA-256
  `03a8cf35659f07bc5ce0f0deec546e920ec3e9ab67a55f3e80cf9d20ecec24a4`.
- `matched-evidence-audit.json`, `matched-guard-inventory-equivalence.json`:
  read-only verification and source-hardening equivalence.
- `matched-rebased-{inventory-equivalence,replay-equivalence,replay-audit}.json`
  and `matched-*-offline-reproduction.json`: final-source inventory, output,
  provenance, and exact cached-reply verification after integration.
- `matched-frozen-dev110*.json`, `matched-dev110-frozen-ready.json`: frozen
  DEV parameters, grid, source bindings, and handoff.
- `chat-cache/`, `matched-*-score.log`, and both tune logs: real model receipts,
  partial/permissive diagnostics, and completion history retained.
- Earlier control56, control69, and DEV64 deterministic research reports remain
  preserved snapshots. They are superseded by the matched-candidate comparison,
  not silently overwritten or treated as fresh accuracy/latency evidence.

Final scoped offline verification after rebase: **329 passed**, covering `tests/decoder`,
`tests/app`, and the independent review suite with `--runxfail`, excluding GPU
and network tests. Scoped Ruff and `git diff --check` pass. The final branch
commit is recorded at delivery. Further work needs human/noisy speech and independent semantic
intent evidence before changing defaults. Full 600-row acoustic accuracy is not
measured: this evaluates all available selected DEV64 and held-out TEST171 pairs,
plus independent clean controls, not every corpus row.

The original [DECODER_REAL_ROUND2.md](DECODER_REAL_ROUND2.md) is immutable:
pilot phone LLM 3/10 versus no-phone 4/10, persistent false terms, unsafe old
aliases, and the old all-negative phone subset remain historical evidence.
Run commands are in [DECODER.md](../DECODER.md#matched-candidates-full-coding-dev110-and-held-out-test).
