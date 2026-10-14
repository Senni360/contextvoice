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

Offline format/evaluator tests: **48 passed**, including raw-offset reconstruction,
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
family are unscored. Predictions can still be saved while silver is pending so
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
Live agent accuracy and gold are pending; genuine wrong counts remain
**not measured**. No mode wins without independent held-out labels.
