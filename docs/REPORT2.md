# ContextVoice sprint 2
Updated 2026-10-13 20:35 CEST. Work continues; build stop21:30, final push21:50.

## What a user can do

Read-only live T3 context refreshes in the background. A warm localhost Whisper
service transcribes; heard-first review offers alternatives. Desktop pastes into
the focused composer without sending. Cloud audio/LLMs require explicit opt-in.

From C:\Users\senni\contextvoice in PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV="$PWD\.env"
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli serve --host 127.0.0.1 --port 8765 --follow-t3 --warm-model --fusion code-suggestions --decision heard-first
```

Open http://127.0.0.1:8765/console/; A accepts, K keeps heard text, numbered keys
choose alternatives. Another terminal with the same environment:

```powershell
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli desktop --server-url http://127.0.0.1:8765 --paste
```

Hold Ctrl+Alt+Space to record; release to transcribe. Recent-thread inference is
not UI focus verification: use --t3-thread <exact-id> to pin a thread. The isolated
mic fork supplies its composer thread through a short-lived context session.
After setup in [T3_MIC.md](T3_MIC.md), run these in separate PowerShell terminals:

```powershell
Set-Location C:\Users\senni\contextvoice
.\scripts\t3_mic.ps1 -Action Server -ContextVoicePort 8765
# Second terminal, same directory:
.\scripts\t3_mic.ps1 -Action Dev -ContextVoicePort 8765
```

Open Dev's pairing URL in Helium, select a thread with prior project messages,
allow physical microphone access, click mic, speak, Stop, and review the composer.
The fork preset explicitly opts in to local hints/code/acoustic/warm CUDA;
ordinary CLI defaults stay unchanged. Neither path presses Send.

Optional cloud: --asr gemini-audio --allow-cloud. Candidate-only cloud resolver:
--resolver llm --model openai/gpt-6-luna --allow-cloud. These can introduce errors
and remain opt-in. OpenAI Transcribe is implemented but its absent key prevents
a measured comparison. ASR hints stay off by default.
Prepared generative opt-in: --resolver generative --model openai/gpt-6.1-sol
--allow-cloud. It sends transcript/prior context, not audio; integration merges21:15.
Fast text variant: --generative-mode spans --model google/gemini-3.8-flash.

Optional speed tier: --asr gemini-lite --allow-cloud --asr-hints selects
Gemini3.1 Lite short/ranked16 policy; use --context-ranking embedding
--context-top-k16 with live context. Cloud spelling context requires --asr-hints.
This is a speed/quality tradeoff, not the default transcription engine.

Experimental selective cloud routing is available with --asr hybrid --allow-cloud
--context-ranking lexical --context-top-k64. It keeps local Whisper unhinted,
sends only routed clips with ranked context, and keeps heard text on cloud failure.
Use it without --warm-model: local GPU ownership ends before network inference.
JSON reports routing-only context and actual cloud status. TEST quality, controls
and latency regressions keep this an opt-in experiment.

## Hard real technical speech

Unhinted raw Whisper errors select the hard clips; context uses abstracts and
strictly preceding transcript. Thus raw0/N is **by selection**, not population
accuracy. References are screened publisher captions, not independently listened
gold. Formatting/inflections and parliamentary names stay separate.

Balanced TEST55 is source-disjoint **replay**:94/110 balanced audio clips had
already been evaluated before rebalance; four speakers overlap DEV/TEST.
Fresh TEST219 uses four new lectures/three new lecturers, with source/speaker
holdout assigned before ASR. Policies froze on balanced DEV before fresh scoring.

| Policy | Balanced hits | FA | WER | Fresh hits | FA | WER |
|---|---:|---:|---:|---:|---:|---:|
| Raw local Whisper | 0/58 | 0 | 16.86% | 0/237 | 3 | 11.28% |
| Conservative fusion | 0/58 | 0 | 16.86% | 0/237 | 3 | 11.28% |
| Heard-first decision | 0/58 | 0 | 16.86% | 0/237 | 3 | 11.28% |
| Actual embedding rank16/64 + conservative | 0/58 | 0 | 16.86% | 0/237 | 3 | 11.28% |
| Code suggestions + GPT-6 Luna | 19/58 | 1 | 14.90% | 114/237 | 12 observed;2 unknown | 9.05% |
| Local + acoustic augmentation (opt-in integration pending) | 28/58 | 1 | 14.09% | 141/237 | 13 | 7.79% |
| Acoustic-only correction (research) | Pending | Pending | Pending | 139/237 | 14 | 7.85% |
| Phone windows + local acoustic augmentation (research) | 29/58 | 1 | 13.92% | 149/237 | 14 | 7.52% |
| Gemini3.8 audio + context | 40/58 | 3 | 15.52% | 172/237 | 6 observed;1 unknown | 13.42% |
| Gemini3.1 Lite short ranked16 | 45/58 | 4 | 13.56% | 156/237 | 6 | 14.27% |
| Generative Sol, raw Whisper + prior context | 46/58 | 0 | 12.13% | 225/237 | 4 | 3.92% |
| Ranked selective Gemini hybrid | 24/58 | 1 | 15.52% | 92/237 | 4 | 12.91% |
| Gemini + conservative | 40/58 | 3 | 15.52% | 173/237 | 6 observed;1 unknown | 13.38% |
| Fitted decision diagnostic, disabled | 0/58 | 0 | 16.86% | 0/237 | 3 | 11.28% |

Fresh Luna217/219 valid, two incomplete outputs; Gemini218/219 successful, one
failure. Failures retain target/word denominators; overall FA is unknown.
Balanced cloud and resolver had no failures. On20 fresh raw-correct controls,
Luna retains24/24 targets but adds FA1 and two word errors; cloud controls are
unmeasured. Sol retains24/24 but adds FA1/four word errors. No automatic-safe claim.

Generative validity check found no caption/crop leakage. Removing18 clips with
any context match of six or more words leaves208/219 targets, FA4, WER3.99%.
Matched raw-only Sol without context gets185/237, FA7, WER5.63%; the separate
n-best/Parakeet no-context arm gets183/237, FA8. General LLM knowledge supplies
much of the public-vocabulary gain; prior context adds about40 targets. A small
completion probe has0/20 verbatim completions and longest match three words;
it cannot exclude public-lecture training exposure. Fresh mean text-client
latency is about3.0s; flash spans reach161/237 at2.2s. Acoustic stacking adds no gain.
See [the validity check](ideas/wildcard-validity.md).

Sol has the strongest public recall/WER; Gemini out-recovers candidate-only Luna.
Balanced warm local
ASR p50/p95:0.427/0.589s. Gemini client p50/p95:2.143/10.434s balanced,
2.539/6.578s fresh (successful calls; encoding/network/spend-lock wait included,
not full E2E). The older easy MIT50 cloud baseline ran12.804/29.034s and was
worse than local46/51 versus50/51; it is a different cohort.

Hybrid routes30/55 balanced and142/219 fresh clips; five/24 cloud failures retain
heard text, so every hybrid FA remains known. Fresh controls gain FA1/seven word
errors. Estimated serial fresh p50/p95 is3.17/30.75s; six separate public cold
end-to-end calls measure12.05/32.64s, with three routed and two cloud failures.
This misses the latency target and does not justify a default. [HYBRID2.md](HYBRID2.md)
keeps replay estimates separate from actual end-to-end timing.

Fast-audio DEV policies froze before TEST. Gemini3.1 Lite short/ranked16 achieved
45/58 on balanced TEST, HTTP p50/p95 1.280/1.545s; total client1.667/9.561s
includes older ledger contention. Ten controls retain10/10 FA0 but gain one word
error. Returned provider/tier is Google AI Studio/flex. Gemini2.5 Lite full and
short prompts produce severe keyword echoes on TEST despite clean DEV; no promotion.
Fresh Lite client p50/p95 1.567/2.083s, HTTP1.311/1.610s, all219 successful;
it loses16 recoveries versus Gemini3.8. Fresh20 controls drop to23/24, FA1,
WER37/437. Timed cropped repair adds zero DEV recoveries and was not promoted.
All912 TEST calls across the three frozen fast-model policies succeeded without
retries. The cheaper2.5 variants are retained as negative experimental evidence.

Target-level overlap explains the local gap: balanced Gemini40 and Luna19 share
16 recoveries, leaving24 Gemini-only and3 Luna-only. Of the24:15 lack a local
candidate,5 were kept/rejected,3 lack context-term entries,1 is a rendering mismatch.
Fresh has86 shared,86 Gemini-only,28 Luna-only;72 of86 Gemini-only have no candidate,
8 lack context,4 are rendering mismatches and2 are resolver failures. Candidate
generation is the main bottleneck. Optional dotted spoken forms add one DEV
offering but no TEST gain; [MISS_FIX2.md](MISS_FIX2.md) gives the analysis.

## Ranking and training

Actual EmbeddingGemma processed399/399 contexts with zero fallback. Fresh full
context covers216/237 target entries; ranked hints cover211 at16 and215 at64.
Conservative outputs do not improve. Code candidate offerings are117 full,
115 at16,117 at64; offerings are not accepted recovery.

Balanced train/calibration/validation has21/53/2 examples and6/4/1 safe cases.
The supported protocol failed validation. A separate weights-only model was
actually fitted and kept disabled; fresh Brier worsens0.2394→0.4875, with zero
substitutions/164 abstentions. No learned win or default enablement.
Eager code substitution reaches116/237 but FA18, an unsafe counterfactual.
See [TRAINING2.md](TRAINING2.md).

## T3 live context and mic

Indexed read-only SQLite reads measured21–33ms. A temporary WAL test allowed
a writer to commit during a reader; no original state was changed. Background
preparation keeps DB queries off the hotkey path. Prepared bundle consumption
p50/p95:5.83/9.82ms including copying; worst-case under50ms is not established.

Term filtering removes path/username/ordinary-prose noise and boosts recurring
user terms. Live junk9→0; T3 rank28→1, Whisper30→2.
Small paired26 actual-user-message/**synthetic-voice** eval (11 labels):
old hints6/11 FA9 WER7.72%→new hints8/11 FA5 WER5.33%;
raw6/11 FA4 WER8.79%. Hints stay off because FA still exceeds raw.

Expanded private data is61 distinct native messages:36 target-bearing/85labels
and25controls,18threads/4projects,8voices with clean/rate/noise. The eligible pool
cannot supply100 target-bearing messages; no padding. All305 matched local ASR
calls succeeded, including actual hinted and semantic-ranked hinted conditions:

| Private synthetic-voice condition | Hits | FA | WER errors/1971 | Negative FA/25 |
|---|---:|---:|---:|---:|
| Raw Whisper | 30/85 | 20 | 223 | 8 |
| Old hinted context | 29/85 | 31 | 235 | 12 |
| Cleaned hinted context | 34/85 | 21 | 220 | 6 |
| Actual semantic64 hints | 36/85 | 21 | 212 | 6 |
| Full conservative pipeline + semantic hints | 37/85 | 21 | 210 | 6 |
| Heard-first or either disabled decision gate | 36/85 | 21 | 212 | 6 |
| Generative Sol, raw + semantic64 prior | 55/85 | 33 | 151 | 13 |
| Flash spans, raw + semantic64 prior | 43/85 | 29 | 170 | 11 |

Semantic ranking used89 nonempty views and33 empty identity views, no fallback.
New semantic-hinted warm ASR p50/p95 0.518/2.603s; clips span up to36.3s.
Full fusion/decision timing is CPU replay with saved ASR, not measured E2E.
The305 local-only conditions made no uploads. Under the user's20:00 authorization,
the frozen public Sol/Flash policies then sent saved transcript/prior context,
with no audio upload or new ASR. All61 messages remain scored; Sol61 successful
requests, Flash45 requests plus16 no-uncertainty skips. Resolver client p50/p95:
Sol4.968/9.816s; Flash1.898/7.580s, excluding saved ASR/context and delivery.

Production's21 strict FA events are19 case/form artifacts and two inherited
genuine ASR substitutions; production adds no genuine wrong term. Sol's33 FA
include12 genuine wrong events (ten newly generated); Flash's29 include eight
(five new). Genuine control errors rise from zero to five/two. Public examples
include Sol/Claude/Gemma confusions; private identifiers stay private. Thus the
recall gain is real but automatic safety does not follow. Only7/85 targets are
literal prior-term entries, so general knowledge versus prior snippets is not
isolated here. [T3_GENERATIVE2.md](T3_GENERATIVE2.md) keeps the strict metric and
the separate case/form diagnosis; hinted-input secondary scores54/85 and50/85,
both FA34. This does not select a new private-data default.

The populated isolated fork used3 prior sample/source messages and5 terms.
Generated speech→MediaRecorder→WAV→real CUDA Whisper→composer: local hints/code/
acoustic yielded “rename you State in AuthProvider.” (1/2 terms), Stop→editable
1008ms. Explicit public-fixture Sol yielded “rename useState in AuthProvider.”
(2/2), pipeline4231ms/Stop→editable4427ms. Acoustic declined the unsupported edit
and kept Sol's result. This preview shows experimental cloud status; a fresh main
run with actual rewrite review metadata is scheduled21:15. No response was mocked
or manually repaired, no Send, owned services stopped. Physical human mic remains
unverified; the commands above support it. [T3_MIC.md](T3_MIC.md) retains both runs.

![Contextual corrected composer preview](results/t3-mic-corrected-context.png)

## Other comparisons

Synthetic DEV56: Haiku5.5/Luna/DeepSeek4.1 each10/10 targets FA0;
WER3.10/2.84/3.62%. Two malformed Luna responses fell back safely.
Sonnet strict-schema53/53 valid versus legacy2/53; protocol/time changed.
Harder synthetic96 is ready, accuracy unmeasured. Easy human MIT100 TEST50
already scores50/51 with no correction opportunities: plumbing rather than recovery proof.

## Validation, spend and research

Full offline suite before hybrid integration:2508 passed,3 Windows privilege skips,54subtests.
Latest merged hard/ranking/training checks203 pass; cloud/eval/CLI/concurrency
checks175 pass. The spend guard now reserves atomically, releases its lock during
provider inference, and settles under lock; outstanding reservations enforce caps.

Recorded ledger$6.952566 at20:35, $4.696069 above$2.256497 starting balance;
unresolved reservations included. Hard cloud settled$0.230616, resolver$0.049779,
private generative$0.341024. Final spend/validation will be refreshed. Data/models stay on D:;
secrets stay uncommitted.

Research acoustic controls retain24/24 targets but gain FA1/two word errors.
Fresh added warm stage mean309ms, p50/p95 289/410ms.
It uses Whisper teacher-forced text compatibility, not calibrated acoustic
probability. Opt-in integration is pending; the hybrid hook can suppress routing
only for exact spans settled by the frozen policy. Neither policy is automatic-safe.
Phone windows add one balanced/eight fresh recoveries with one extra fresh FA;
audio retrieval adds no recovery beyond phones. All acoustic arms retain one
fresh control FA. Focused-context/spoken-form primary gets20/58 FA1; a frozen
memory ablation gets23/58 FA1, exploratory rather than a new primary selection.
See [context union](ideas/context-union.md). Product defaults remain unchanged.
Research tracks review21:15: contextual spoken forms/confusion memory and
generative/disagreement/local audio-LLM. Generative GPT-6.1 Sol uses a single
raw Whisper hypothesis and prior context, with ten clean balanced controls.
Public validity results accompany the225/237 headline above; private correction
remains less reliable. Opt-in integration is prepared and tested separately.
The Parakeet/five-best pilot did not improve the objective and was dropped before TEST.

Next three steps: improve local candidate coverage with safe negatives; deploy
selective cloud only after latency/FA checks; validate real coding dictation with
human references and more live-thread correction opportunities.
