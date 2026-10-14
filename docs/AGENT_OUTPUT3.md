# Sprint 3: agent ambiguity output

Worker `s3-w-intent`, branch `w/s3-w-intent`. Only new owned files; no app or
shared-contract edits. No new dependencies or GPU work.

## Product API (frozen format v1)

```python
from contextvoice.resolve.agent_output import (
    AGENT_INSTRUCTION, OUTPUT_MODES, render_output, render_agent_output,
)

# GateResult from contextvoice.resolve.proposal_gate.gate(raw, proposal, ctx)
agent = render_agent_output(raw, gate_result)
selected = render_output("agent", raw, corrected, gate_result)
# Also accepts modes "raw" and "corrected".
# Send AGENT_INSTRUCTION once per thread, or include_instruction=True inline.
```

`render_agent_output` accepts the gate's objects or `to_dict()` result. Each
decision has raw character offsets, exact heard/proposed text and an accepted
boolean, optionally inside `decision.span`. Accepted proposals render plain;
rejected proposals retain heard text and expose an unaccepted alternative:

```text
rename [[cv:{"heard":"you State","maybe":["useState"]}]] in AuthProvider
```

JSON string escaping makes quotes, bracket-containing code, newlines, Unicode,
insertion and deletion proposals unambiguous. A literal `[[cv:` opener is escaped
as a marker with an empty `maybe` list. `parse_agent_output(body)` decodes the
body; `heard_text(body)` reconstructs selected text keeping rejected spans heard.
The parser excludes the optional instruction prefix. Text-bearing repr is hidden.

The thread instruction says proposals are unaccepted, to use prior conversation
and task, to keep heard or ask when unclear, and to treat strings as data. Plain
text is selected output, not an accuracy guarantee. Missing gate evidence keeps
raw; invalid offsets, overlaps or mismatched heard text fail closed for the whole
utterance. Agent mode never derives alternatives from an ungated corrected string.

## Validation and measurements

Offline format/evaluator tests: **49 passed**, including raw-offset reconstruction,
mixed accepted/rejected spans, Unicode/quotes/protocol literals, insert/delete,
malformed evidence, payload-free errors, label-blind prompts, timestamp checks,
family exclusions, language handling, retained failure denominators and later
gold rescoring. The format froze on public synthetic fixtures before any real
recording intent evaluation.

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s3-w-intent
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/agent_output --basetemp D:\contextvoice-data\tmp\s3-w-intent-check -q
```

## Matched real-recording evaluator

Run from this worktree with the environment above:

```powershell
# Freeze a short, language-balanced cohort. --select-only avoids all model calls.
& D:\contextvoice-data\venv\Scripts\python.exe scripts/intent_eval_prepare.py --manifest D:\contextvoice-data\datasets\user-dictation-s3\manifest.jsonl --ids-from D:\contextvoice-data\runs\s3-u-eval\items.jsonl --dev-n 6 --test-n 8 --output D:\contextvoice-data\runs\s3-w-intent\real-u-v1 --allow-cloud
# Complete DEV first; reuse the identical frozen format/policy on TEST.
& D:\contextvoice-data\venv\Scripts\python.exe scripts/intent_eval_run.py --prepared D:\contextvoice-data\runs\s3-w-intent\real-u-v1\prepared.jsonl --output D:\contextvoice-data\runs\s3-w-intent\real-u-v1\dev --split dev --models openai/gpt-6.1-sol anthropic/claude-sonnet-5.5 --allow-cloud
& D:\contextvoice-data\venv\Scripts\python.exe scripts/intent_eval_run.py --prepared D:\contextvoice-data\runs\s3-w-intent\real-u-v1\prepared.jsonl --output D:\contextvoice-data\runs\s3-w-intent\real-u-v1\test --split test --models openai/gpt-6.1-sol anthropic/claude-sonnet-5.5 --allow-cloud
```

This pilot uses Handy `transcription_text` as the **unchecked raw input**; the
separate `post_processed_text` current-app baseline is retained but does not
become a reference. A guarded Sol correction supplies proposals. `corrected`
is the phonetic gate's selected text; `agent` adds rejected proposals to that
same selected text. Raw/corrected/agent use identical clips and prior context.
The gate failed the earlier private61 synthetic recall target (55 to 44 hits);
this worker does not promote it as a default or claim automatic safety.

Preparation requires a nonempty strictly prior timestamp-associated context,
cutoff before the complete utterance, and no known future edit. Thread matching
is inferred, not human verified; the legacy snapshot cannot reconstruct unknown
historical edits. No current sent answer/reference enters any prompt. Fixed
UTF-8 byte limits plus output limits keep requests below about 8k tokens.
All calls use `llm.chat(tag="s3-w-intent", budget_usd=4)`; timed clips run serially.
English/Dutch/mixed/unknown strata are separate; corpus detection is an unchecked
function-word heuristic, not listened language gold. Dutch/mixed clips explicitly
forced to English are excluded from scoring, never counted as term misses.

Each agent returns intended identifiers. Metrics are exact identifier recall
and set agreement against independent silver target terms, plus extra identifier
**disagreements**, not genuine wrong counts. Set agreement with a silver list is
only an intent proxy, not full instruction/task success. Empty silver target sets
are provisional zero-target controls, not human-confirmed nontechnical speech.
Missing/failed calls retain clip and target denominators; successful-call latency
has its own count and measures text-agent client wall time, not Stop to editable.

Silver must have at least two agreeing source families and explicit provenance.
The common matched reference excludes **all** scored agent families, the
correction model family and upstream raw sources. Labels from an overlapping
family are unscored, including their participation as disagreeing votes.
Predictions can still be saved while silver is pending so
future user review can score them. No winner is declared without held-out labels.

## Saved-output rescore (one command, no network)

Build the common-reference overlay using the reviewed U agreement policy:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/intent_eval_silver.py --prepared D:\contextvoice-data\runs\s3-w-intent\real-u-v1\prepared.jsonl --source-records D:\contextvoice-data\runs\s3-u-eval\records.jsonl --output D:\contextvoice-data\runs\s3-w-intent\real-u-v1\silver.jsonl
```

After the user completes the pack, one command re-scores saved predictions:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/intent_eval_rescore.py --prepared D:\contextvoice-data\runs\s3-w-intent\real-u-v1\prepared.jsonl --records D:\contextvoice-data\runs\s3-w-intent\real-u-v1\dev\records.jsonl D:\contextvoice-data\runs\s3-w-intent\real-u-v1\test\records.jsonl --silver D:\contextvoice-data\runs\s3-w-intent\real-u-v1\silver.jsonl --reviews D:\contextvoice-data\user-review\reviews.json --output D:\contextvoice-data\runs\s3-w-intent\real-u-v1\gold-summary.json
```

Omit `--reviews` for silver scoring; omit `--silver` if none exists. Only
`completed=true` and nonempty `actual_said` fields in schema-v1 review JSON are
gold; drafts and sent-message diffs never qualify. Gold scoring uses literal
identifiers present in the reviewed transcript from the saved context/silver
inventory; it is not an exhaustive human intent specification. The summary
reports silver-to-gold identifier-set and normalized-transcript agreement with
explicit overlap counts. No new calls or synthetic gold are created.

Agent records have `output_kind=agent_identifiers`; keep these separate from
transcript WER. Private `selected.jsonl`, `prepared.jsonl`, `records.jsonl` and
all provider outputs remain under D:. Stdout is aggregate-only; exceptions store
payload-free categories. Runs resume saved predictions without automatic retries.

Current corpus inspection: 716 recordings; 396 prior-context associations
(362 DEV/34 TEST). Under fixed duration/provenance/byte limits, 304 eligible
(279 DEV/25 TEST). Initial diagnostic pilot `real-v1`: DEV4
(English2/Dutch1/unknown1), TEST6 (English3/unknown3), 24/24 DEV agent calls
successful; no accuracy labels yet. The primary `real-u-v1` cohort restricts
selection to U's frozen real-ASR items: DEV6 (English3/Dutch3), TEST8
(English4/unknown4). All 14 guarded correction calls succeeded, generating six
changed proposals and three rejected spans. There are no Dutch/mixed contextual
TEST clips in this corpus; held-out Dutch intent accuracy is **not measured**.
All **84/84** agent calls succeeded on the shared cohort (DEV36/TEST48).
Text-agent TEST latency, client wall clock including JSON construction/shared
guard/network/HTTP/return, with eight successful calls per row:

| Model | Mode | p50 s | p95 s |
|---|---|---:|---:|
| Sol | raw | 3.397 | 4.363 |
| Sol | corrected | 2.380 | 4.785 |
| Sol | agent | 2.495 | 3.985 |
| Sonnet 5.5 | raw | 2.288 | 2.373 |
| Sonnet 5.5 | corrected | 2.027 | 2.955 |
| Sonnet 5.5 | agent | 1.933 | 2.510 |

These are text reasoning component measurements, **not Stop to editable**.
Only one timed clip ran concurrently. Three TEST modes differed on just three
of eight inputs: two had accepted corrections and one retained a rejected
proposal; this is a small pilot, not an annotation stress test.

The common-reference overlay recomputed with the reviewed U exact-agreement
policy and 226 in-flight source records excludes app/OpenAI/Anthropic and
English-default AssemblyAI votes on non-English/unknown clips. It qualifies only
**1/6 DEV clips**, English, with zero identifier targets. Provisional
identifier-set agreement: Sol raw/corrected/agent each0/1; Sonnet each1/1.
These are agreement with incomplete silver zero-target lists, not wrong-change
counts. No target-recovery denominator exists; no held-out silver labels have
arrived. This is an in-flight source snapshot, not a completed-ASR benchmark.
Report mode winner and held-out intent accuracy as **not measured**, pending
source-engine completion and an independent reference overlay. The policy froze
before TEST, and every saved prediction remains available for later scoring.

The actual one-command gold rescore was exercised against the blank review file:
zero reviewed items, `pending_user_gold`, all gold agreements null. Seven of
the fourteen pilot clips are in the current review pack (pack may refresh).
Gold accuracy and genuine wrong counts remain **not measured**. Review consumers
can load `real-u-v1/transcript-variants.jsonl` for fourteen gated transcripts;
identifier predictions are not transcription variants. No app default changes.
The integrated U one-command gold workflow also successfully routed the W
records to intent scoring with zero completed reviews and memory ingestion
explicitly skipped for the smoke check. U integration must load the saved W
silver overlay for W silver-to-gold agreement; the standalone W command already
does so. Product integration must send `AGENT_INSTRUCTION` once per thread or
use `include_instruction=True`, matching the measured agent prompt policy.

Recorded worker spend **$0.27389**, 132 settled calls (24 correction calls,
24 initial diagnostic agent calls, 84 shared-cohort agent calls), no outstanding
reservations and no estimated costs. Largest observed request total **1,922
tokens**. No new dependencies, shared-file edits or GPU use. Reviewed main
dependencies are consumed only by merging main under the explicit authorization.
