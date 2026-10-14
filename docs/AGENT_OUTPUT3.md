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

Offline format tests: **21 passed**, including actual raw-offset reconstruction,
mixed accepted/rejected spans, Unicode/quotes/protocol literals, insert/delete,
malformed evidence and payload-free errors. The format froze on public synthetic
fixtures before any real recording intent evaluation.

```powershell
Set-Location C:\Users\senni\contextvoice-wt\s3-w-intent
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/agent_output --basetemp D:\contextvoice-data\tmp\s3-w-intent-check -q
```

Agent-intent accuracy on real recordings: **not measured yet**; the R corpus and
independent silver references are pending. Gold and genuine wrong counts remain
unmeasured until explicit user review. T3 sent messages are unchecked context
only, never references; only strictly preceding messages may enter prompts.
