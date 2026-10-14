# Sprint 3 proposal gate

`contextvoice.resolve.proposal_gate.gate(raw, proposed, ctx=None, acoustic=None,
config=None)` returns `GateResult`. It performs no cloud calls or GPU work.
Pass a string or `Transcript` as raw and **strictly preceding** `ContextBundle`
or mapping as context. Current/future sent messages and labels are excluded.

`result.text` applies accepted edits; `result.rejected` retains alternatives for
W. Each decision has `span.start/end` character offsets into raw text,
`span.proposed_start/proposed_end` into the proposal, heard/proposed strings,
accepted/reason, phonetic distance, context support and acoustic status.
Edits are disjoint; multiword replace operations are atomic. Independent safe
edits survive beside rejected ones. Whitespace outside edits stays as heard.
Text-bearing fields are excluded from repr. `to_dict()` contains private text:
write it only under `D:\contextvoice-data`, never to logs or git.

Case/identifier formatting and trailing sentence punctuation are accepted
without G2P/audio. Semantic path/operator/apostrophe/decimal changes abstain:
G2P discards their distinguishing marks. Other nonempty replacements use the
existing eSpeak phonemizer and feature-weighted normalized phone edit distance.
Prior term/spoken-form or prior snippet spelling supports the known threshold;
context never substitutes for sound evidence. Unknown spellings face a stricter
threshold. Unsupported/long changes retain heard text. Identical homophones
remain an unresolved semantic risk; this gate is not a calibrated safety proof.

Optional `acoustic(ProposalSpan)` returns `AcousticEvidence` or a mapping with
`accepted: bool | None`, `measured: bool`, `audio_mean_delta: float | None`.
The callback owns exact-span audio/time alignment and `gpu_lock()` for GPU use.
When supplied, semantic edits require measured positive evidence; negatives
veto, missing/unmeasured/error/invalid payloads abstain. Positives relax the
phone limit and can support insertions/deletions. They do not override structural
or span-size guards. Case/form edits skip the callback. No exception text or
extra callback fields is retained. Scores/distances are not probabilities.

Threshold provenance: initial engineering defaults **0.22 known / 0.12 unknown /
0.40 measured acoustic**, maximum 12 tokens, English G2P. These inherited values
were frozen and checked on authored public fixtures before private replay.
There is no private-test threshold search or review-based tuning. Fixtures live
in `tests/proposal_gate/public_dev.json`; output records the fixture SHA256.

From the assigned worktree, in PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/proposal_gate -q --basetemp D:\contextvoice-data\tmp\s3-s-gate-tests
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_replay.py --mode public-dev
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_replay.py --mode private61
```

Replay outputs: `D:\contextvoice-data\runs\s3-s-gate`.
The private61 replay uses saved Sol/Flash and frozen raw/prior context only,
without ASR/audio/cloud/GPU calls. Written-reference accuracy and survival of
inherited wrong-event diagnoses are **retrospective synthetic diagnostics**.
They do not establish genuine wrong counts on real user voice. References and
the old diagnoses enter only post-gate scoring, never the gate itself.

For actual R/U proposals, prepare JSONL records with `id`, `arm`, `raw_text`,
`text` (proposal), `context` (bundle), `context_scope: "strictly_prior"`, `split`
and `label_tier`. Then run:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/proposal_gate_replay.py --mode records --input D:\contextvoice-data\runs\s3-s-gate\prepared.jsonl --output D:\contextvoice-data\runs\s3-s-gate\real
```

`records.jsonl` supplies `id/arm/text` for U's saved-output gold rescorer and the
review pack; `gate` preserves rejected alternatives. Real-record replay reports
changes/abstentions only. Silver accuracy requires independent agreement labels;
genuine wrong changes remain unmeasured until explicit user review. Reported
gate timings are CPU component measurements, not Stop-to-editable latency.

No dependencies added; uses the existing phonemizer/eSpeak stack. Shared files
and `generative.py` are unchanged. Product owns pipeline integration.
