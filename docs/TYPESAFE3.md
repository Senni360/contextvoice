# TypeSafe / Jev sprint 3 decision experiment

The new `contextvoice.decision.typesafe.TypeSafeBackend` implements the existing
`Backend.propose` contract, usable through `Decider(...).decide(span, candidates, ctx)`.
This is an opt-in text decision backend; no ASR, audio, GPU, app inspection or
generative chat calls. No product defaults or shared modules were changed.

## Official interface and reachability

Verified 2026-10-14 against the [official API](https://docs.typesafe.ai/api) and
[model reference](https://docs.typesafe.ai/models), linked by the vendor's
[home page](https://typesafe.ai/). Only
`POST https://api.typesafe.ai/v1/systemone` receives `TYPESAFE_KEY` as a bearer token.
No alternate hosts, redirects, guessed credentials or retries. Pin `jev-1.13.0`;
response model drift fails closed. Two choice questions select an offered option
and request keep/substitute/ask. Their distributions are validated independently.

The first synthetic canary returned HTTP 200 in **269.70 ms**, model matched,
364 input / 34 output tokens. Estimated tariff cost **$0.000015288**, not invoice
verification. Output tokens are free under the pinned published input tariff
$0.042/M tokens. Discovery completed in minutes, within the 30-minute limit.
Sanitized discovery artifact: `D:/contextvoice-data/runs/s3-y-jev/discovery.json`.

## Calibration and failure behavior

Vendor choice probability is stored only in `Proposal.score`. Vendor confidence
is a distribution statistic, [not the selected option's probability](https://docs.typesafe.ai/confidence).
Neither proves calibration for this speech task. `Proposal.probability` and
`calibration_id` remain unset. The default Decider preserves heard text and can
offer an alternative as `ask`; automatic substitution requires a separately
fitted empirical calibration with matching backend identity. A vendor `ask`
remains an abstention even after calibration. No thresholds were fitted here.

Requests are at most 6,000 UTF-8 bytes (well under 10k tokens), at most 16 options,
2,000 context characters, 10-second timeout, 16k response bytes. Provider failures
retain heard text; only fixed reasons and allowlisted aggregate observations
escape. The shared `spend.jsonl` and `spend.lock` track TypeSafe under tag
`s3-y-jev`, independent $1 cap. Reservations remain on unknown failures; settled
costs are usage-based estimates. No request/response text enters the ledger.

## Run

From the assigned worktree, PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe scripts/decision_typesafe_eval.py --allow-cloud
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/typesafe tests/decision --basetemp D:\contextvoice-data\tmp\s3-y-jev-check -q
```

The runner uses authored synthetic English/Dutch/mixed fixtures, serial requests
and a caller-owned warm HTTP client. It reports separate language strata and
client wall time including payload build, upload, HTTP and ledger settlement.
These are text decision timings, not Stop-to-editable timings. Optional
`--gate-source <proposal_gate.py>` compares the S gate read-only before integration,
recording its source digest. After integration it imports the gate normally.
Saved text variants stay under `D:/contextvoice-data/runs/s3-y-jev/synthetic`.

## Measured synthetic comparison

Frozen authored fixture run, 16 serial calls, **16 successful / 0 failed**. Two
deliberately ambiguous items were excluded from authored accuracy and Brier.
Provider selected the expected rendering **8/14**, alternative-probability Brier
**0.23194** (14 successful labeled items; this diagnoses scores, does not fit
calibration). Default and provider-action diagnostic output each matched **8/14**.
The default retained every heard span: **0/6** positive renderings recovered,
**0/8** authored negative controls changed. Provider asked no questions; its one
substitute action selected the heard option and was conservatively kept.

The S gate matched **12/14**, recovered **5/6** positives and changed **1/8**
authored negative controls. Gate source SHA-256:
`5673068198ed4c75e3601958d1a22d1536f2a713933fce1664d80daa6c7fa295`.
This comparison used the worker's read-only source, without merging its branch.

English: selected **5/9**, S gate **7/9**, 10 total calls. Dutch: selected **3/3**,
S gate **3/3**, three calls. Dutch/mixed: selected **0/2**, S gate **2/2**, three
calls including one ambiguity. These strata are fixture-author language labels,
not automatic detection validated on real audio. Dutch words were never forced
into English or reported as real-user term misses.

Serial warm client wall time p50/p95 **428.78 / 652.63 ms**, including request
serialization/reservation/upload/HTTP/parse/settlement, excluding offline S gate.
Estimated input-usage cost **$0.000386106** plus canary **$0.000015288** =
**$0.000401394**, recorded in the shared spend ledger; no billed-cost verification.
Aggregate `summary.json` and saved variants `records.jsonl` are under
`D:/contextvoice-data/runs/s3-y-jev/synthetic`. Threshold fitting: **none**.
This small diagnostic provides no reason to promote Jev or displace the S gate.
Task calibration, real-voice silver and user-gold FA remain **not measured**.

## Limitations and integration

Synthetic diagnostics are plumbing/decision comparisons, not real-voice accuracy
or proof of calibrated probabilities. Ambiguous fixtures are excluded from
authored accuracy/Brier, retained in action/failure/timing counts. Real-corpus
silver, private61 retrospective and user-gold calibration/FA are not measured.
No sent T3 messages serve as labels or correction learning. Future contextual
evaluation must use only genuine strictly prior context, exclude upstream
engine families from silver and separate language strata. Handy raw and app
post-processing remain distinct unchecked baselines. Gold evaluation belongs to
the review workflow and must include silver-to-gold agreement.

Lead/product integration: import the new backend directly; existing
`decision.backends.JevBackend` / `--decision jev` remain the older stub until the
product owner wires them. No new dependencies; uses existing httpx/filelock.
No shared file change requested. Backend identity includes pinned model, prompt
and limits, invalidating calibration if any change.

Validation: **76 passed** across `tests/typesafe` and existing `tests/decision`;
Ruff and whitespace checks passed. Tests cover missing key, schema/model drift,
bounded requests/responses, sanitized HTTP/transport failures, shared ledger
reservations, empirical-calibration requirement, ask veto and diagnostic
failure/ambiguity denominators. No network/GPU needed for tests.
