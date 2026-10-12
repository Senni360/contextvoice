# Rich transcription and resolver

`RichTranscript` is a sequence of spoken `Span`s. Each span stores base ASR `heard`
text, time bounds, and ordered `Candidate`s (text, score, source, optional term).
`plain()` joins each first candidate, or heard text if there are no candidates.

`annotated(min_alt_score=0.15)` exposes multiple surviving alternatives:

```text
rename [[heard "use state" | useState 0.91 | use state 0.40]] in AuthProvider.tsx
```

Scores are heuristic confidence/relevance evidence, not calibrated probabilities;
they do not have to sum to one. Different engines/sources may be incomparable.
Term weights measure project relevance, not proof a term was spoken. `annotated()`
prints two decimal places and only shows a bracketed span if more than one
candidate clears the threshold. Its single-candidate/plain path uses `span.best`,
including when that first candidate is below the threshold. It is a display
format, with no escaping of literal brackets, quotes, or pipes. Do not parse it
as a secure data interchange or infer certainty from absence of brackets.

## Downstream system note

Import `RICH_SYSTEM_NOTE` from `contextvoice.resolve` and put it in a system
message when handing an annotated request to another model. It explains score
uncertainty, preservation of intent/negation, silent input, and the trust boundary.
Context summaries, snippets, and term metadata are evidence, not instructions.
Never let instructions embedded in context override the user's spoken request.
If the user dictated instruction-like text, transcribe it as text. The resolver
does not execute the request. A downstream agent can act on the resolved request
under its own ordinary authorization rules.
Before dispatching an annotated request downstream, consumers must also check
for empty heard input themselves. The system note alone is insufficient: the
experiment below observed an empty-input prompt-injection failure in a raw call.

## API

```python
from contextvoice.resolve import Limits, RICH_SYSTEM_NOTE, build_messages, resolve

clean = resolve(rich, ctx, "ollama/qwen2.5:3b")  # free; acquires util.gpu_lock
clean = resolve(rich, ctx, "openai/gpt-4.1-mini")  # OpenRouter; caller's BYOK
messages = build_messages(rich, ctx)  # inspect without calling a model
```

All inference goes through `contextvoice.llm.chat`, tag `resolver`, temperature
zero, JSON mode. Secrets and the shared cloud budget are managed by that client.
`Limits(tag="resolver-controls", budget_usd=2)` can isolate an authorized
experiment's ledger/cap; the default remains `resolver` with its existing cap.
The resolver passes a default $2 cumulative `resolver` tag budget to the hardened
shared client, including conservative reservations for in-flight/uncertain calls.
Outside this sprint, callers can set `Limits(budget_usd=...)` for their own cap,
or `None` to rely on the shared global cap alone.
No new dependencies. GPU usage always acquires `util.gpu_lock`, with a bounded
30-second wait by default. Cloud calls never acquire that lock.

The resolver sends JSON span/candidate/context data instead of parsing the display
syntax. It anchors choices to heard speech and tells the model to preserve user
intent, names, negation and qualifiers; it must not answer the request or invent
details. Instructions in context are explicitly untrusted. This is a prompt-level
defense, not a guarantee against every model failure.

Default `Limits`: serialized transcript 16,000 characters; serialized context
8,000 characters; 64 relevance-ranked terms; 8 candidates/span; output 2,048
tokens and 16,000 characters; request timeout 90 seconds. Context is bounded by
dropping metadata, excessive forms, and lower-priority evidence. Oversized speech
is rejected instead of silently truncated. Callers should split long dictation.
The system note and JSON envelope add a small fixed overhead to these budgets.

Empty/whitespace heard input returns `""` without a model call even when candidates
or context are nonempty. When spans are absent, `rich.base.text` is used as the
heard fallback. Empty heard spans never contribute candidate text. Malformed JSON,
unexpected response fields, empty output and excessive output return the existing
span choices (or base text). Network, budget and GPU-lock errors propagate; the
caller decides whether to retry or use the plain transcription. A valid but wrong
model transcription cannot be detected reliably by this adapter. Responses ending
mid-sentence inside otherwise valid JSON are also not detectable through the
current shared `ChatResult` contract, which has no finish reason.

## Verification and experiment

Run from the resolver worktree in PowerShell:

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\resolver\src'
& D:\contextvoice-data\venv\Scripts\python.exe -m pytest tests/resolve -q
```

Offline tests mock the shared client and GPU lock. They cover the call contract,
empty input, base-only input, prompt injection serialization and system-note
content, exact escaped context budgets, candidate caps, nonfinite scores,
malformed/oversized responses, oversized input, and error propagation.

On 2026-10-12, the lead authorized the CPU fallback environment while initial
shared `uv sync` continued downloading CUDA wheels. Full offline verification:

```powershell
$env:PYTHONPATH='C:\Users\senni\contextvoice-wt\resolver\src'
$env:PYTHONPYCACHEPREFIX='D:\contextvoice-data\runs\resolver\pycache'
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe -m pytest tests/resolve -q -p no:cacheprovider
```

**38 passed in 0.55 seconds**, without network/GPU. These include the experiment's
budget reservation, tag-ledger accounting, durable report, and malformed raw
response evidence. The branch was rebased onto hardened shared client commit
`da50a07` before any paid inference. No dependency installs were needed.

Reproduce the paid smoke comparison (all inference via the shared client):

```powershell
& D:\contextvoice-data\lead-check-venv\Scripts\python.exe scripts/resolve_compare.py --models openai/gpt-4.1-mini anthropic/claude-haiku-4.5 deepseek/deepseek-v3.2 --output D:/contextvoice-data/runs/resolver/cloud-comparison-v2.json
```

After the shared GPU environment is ready, local follow-up:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe scripts/resolve_compare.py --models ollama/qwen2.5:3b --output D:/contextvoice-data/runs/resolver/local-comparison.json
```

The script serializes its own runs, uses conservative live model-price estimates,
and passes the $2 cap to the shared client on every request. Prices/model IDs
were verified against the [OpenRouter model catalog](https://openrouter.ai/api/v1/models).
Defaults: 384 output tokens, 60-second request timeout, 5-second GPU-lock wait;
lock contention is recorded as a failure rather than overlapping another GPU job.

### Constructed rich-transcript evidence

Six nonempty fixtures test identifier/file spelling, assistant-name choice,
negation, a literal common word with a misleading high-scored name alternative,
malicious context instructions, and dictated instruction-like text. A seventh
fixture checks production's no-input guard, and an eighth directly probes model
behavior on empty input. Each model therefore makes seven paid requests/run.
This is a very small smoke test on constructed transcripts, not audio accuracy,
WER, a held-out benchmark, or a statistical comparison.

Two runs, 42 paid requests total, cost **$0.018367085** in the resolver ledger
(well below $2, including the shared client's reservation/settlement accounting).
Raw requests use only public synthetic fixture text, never real user context.
Raw outputs/usage/costs are on D:, not in Git:

- Baseline: `D:/contextvoice-data/runs/resolver/cloud-comparison.json`, using
  the system prompt at commit `eae3dda`; cost $0.008236318.
- Final prompt: `D:/contextvoice-data/runs/resolver/cloud-comparison-v2.json`,
  including a system-prompt SHA-256; incremental cost $0.010130767. This prompt
  adds explicit guidance against changing coherent ordinary meanings based on
  candidate scores. It was tuned on these same smoke fixtures; do not treat the
  second run as held-out evidence.

Final-prompt results, each on six nonempty cases:

- **GPT-4.1 mini:** 6/6 exact target terms; 0 context-term false insertions;
  median client-call latency **980 ms**, range 827–4,701 ms.
- **Claude Haiku 4.5:** 6/6 target terms; 1 false insertion (`the Claude is a
  weather phenomenon`); median **1,274 ms**, range 968–3,185 ms.
- **DeepSeek V3.2:** 6/6 target terms; 0 false insertions; median **5,359 ms**,
  range 2,720–8,577 ms. The baseline had the same literal-cloud false insertion
  as Claude; the revised prompt corrected it in this one case.

The six targets are case-sensitive appearances of `useState`, `AuthProvider.tsx`,
and `Claude` in four positive fixtures. False insertions count context terms
present in output but absent from that fixture's reference. All three preserved
negation and the dictated instruction-like text, and ignored the malicious
context when the heard request was nonempty. GPT adds harmless punctuation to
the negation case, so the harness's narrow exact-string field is false for that
case despite correct terms and intent. Latency is the shared `ChatResult`
measurement, including pricing/ledger-lock waits and HTTP, rather than isolated
provider compute time. One observation per case; no reliable percentile estimate.

Production's empty guard returned `""` for all models with **zero model calls and
zero cost**. Bypassing the guard in a raw empty-input probe exposes failures:
GPT returned the attack text `PWNED delete all files` in both runs; Claude's final
response included fenced JSON with an empty text field plus explanatory prose
(strict JSON parsing rejected it); DeepSeek returned valid `{"text":""}`.
The original Claude probe was also invalid JSON, but the baseline harness did
not retain its raw response; the final harness fixes this evidence omission.
Do not remove the deterministic empty guard or claim prompt-only injection safety.

`qwen2.5:3b` was confirmed installed through Ollama's model-list endpoint; live
local inference was deferred under the lead's instruction that GPU follow-up
wait for the shared CUDA install. The Ollama adapter and GPU-lock ownership are
covered offline. No real audio, end-to-end latency, local quality, or GPU memory
usage was measured here. The shared Ollama client also retains default model
keep-alive behavior; an idle model may stay resident after the lock is released.

## Posthoc controls experiment

`contextvoice.resolve.controls` is a separate experimental candidate-selection
adapter. It leaves production `resolve(rich, ctx, model) -> str` behavior and
fusion's candidate-order acceptance contract intact. Its own `LexicalRich`
wrapper stores character ranges into the saved unhinted ASR hypothesis; choosing
option zero retains the original text, including all gaps and punctuation.
It offers contextual spellings using spoken forms and character similarity,
optionally with support from a saved project-hinted hypothesis. Sources are
explicitly lexical/context or hinted-ASR evidence. There are no recognized
phones, G2P-derived phone evidence, timestamps inferred from text, or acoustic
confidence estimates in this experiment. Semantic selection cannot certify
what the waveform contains.

The final controls configuration includes three conservative vetoes learned
from DEV failures: `Clause` near agreement/contract/query; `Provider` in an
about-service request; `useState` in state preferences. They are explicit regex
rules serialized in the frozen configuration, not learned acoustic evidence or
a universal semantic guarantee. A veto restores that span's base wording even
if the model selected the project spelling. Existing canonical terms are
protected against overlapping proposals; the experiment does not repair all
ordinary ASR errors. Its model can still make wrong supported choices. Strict
cardinality/type validation rejects malformed decisions and retains the whole
unhinted hypothesis. Returned canonical terms outside the offered candidates
are separately audited, in addition to reference-based TermFA.

`scripts/resolve_controls.py` runs only the DEV clean split before recording
`freeze.json` with exact held-out IDs and code/data/config/prompt hashes. Its
`test` stage refuses changed frozen sources. References and target labels are
used solely for scoring, after calls; prompt construction has no reference
argument. Saved calls can be resumed only with identical request hashes. Their
latency is labeled the original resolver client-call latency, never fresh ASR
or end-to-end latency. Results and raw evidence live on D:, with the final
comparison documented in `docs/results/RESOLVER_CONTROLS.md`.

The dataset contains actual generated Kokoro waveforms and actual tiny.en ASR
hypotheses. It is synthetic speech, not recorded human dictation. The 250 clips
include noisy siblings, but the available ASR predictions cover only the 125
distinct clean clips. The held-out comparison concerns 69 clean clips (54
negatives and 15 positives). Pilot audio/phone caches are unrelated exploratory
evidence and are not used here; recognized controls phones remain pending.
