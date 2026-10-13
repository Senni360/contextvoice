# Sprint 2 hybrid audio

`contextvoice.asr.hybrid.WhisperHybridEngine` is the lazy CLI factory. Its default
gate is content-word probability <0.35 or frozen candidate score >=0.75, with
successful cloud text selected after routing. It exposes
`needs_context_for_routing=True`, accepts `device`, `allow_cloud`, `model`, and
releases local GPU admission before cloud. It exposes no retained CUDA session.

CLI (supply an audio file and project context):
```powershell
python -m contextvoice transcribe speech.wav --repo . --asr hybrid --allow-cloud --context-ranking embedding --context-top-k 64 --fusion none
```

`contextvoice.asr.hybrid.HybridEngine` implements opt-in local Whisper first,
reference-free escalation, then Gemini audio with caller-supplied ranked context.
`route(Transcript, ContextBundle, HybridConfig)` uses real saved word confidence
and frozen `fusion.code_suggestions` candidates. It receives no targets or
references. Suggestion scores are lexical heuristics, not calibrated confidence.

```python
from contextvoice.asr.whisper import WhisperEngine
from contextvoice.asr.cloud import GeminiAudioEngine
from contextvoice.asr.hybrid import HybridEngine, HybridConfig

engine = HybridEngine(
    WhisperEngine(local_files_only=True),
    GeminiAudioEngine(allow_cloud=True, spend_tag="s2-hybrid", budget_usd=1.5,
                      max_context_terms=64),
    allow_cloud=True,
    config=HybridConfig(),
)
transcript = engine.transcribe(mono_float32_16khz, ranked_pre_recording_context)
heard = engine.last_result.heard
```

Local ASR receives no hints, matching the retained raw baseline. Cloud receives
bounded ranked spelling guidance, never the reference. Without explicit
`allow_cloud=True`, no cloud engine is called. Failures and empty responses keep
heard, with no retries or provider exception text. Changed transcripts expose no
invented word timestamps/confidence. `last_result` exposes route reasons, heard,
cloud status and measured stage durations; the caller owns context preparation
and GPU admission/model lifetime.

`merge_mode="context"` accepts complete context spelling replacements while
preserving local prose, spacing and negation; pure insertions/deletions are
rejected. `merge_mode="cloud"` selects the complete successful audio transcript
after routing. DEV compares both before freezing a policy.

Run `scripts/hybrid_s2.py --help` with the shared Python, this worktree's `src`
on `PYTHONPATH`, and `CONTEXTVOICE_ENV=C:/Users/senni/contextvoice/.env`.
Modes: `tune` (DEV only), `replay`, `cloud` (ranked audio, explicit consent),
`e2e` (small actual local/cloud run). All outputs require a new D: directory.
Use `--ready`, `--contexts`, `--split`, `--out`; evaluation requires `--policy`.
`--cached-cloud` reuses immutable saved hypotheses. `--cloud-source
actual_ranked` verifies both audio and ranked-context hashes. Old unranked cloud
replay is diagnostic. `--dev-union` collects the DEV gate union without repeats.

Metrics use the complete fixed FA inventory and separate lexical, zero-WER
negative-control, and formatting cohorts. Serial saved-local-plus-cloud latency
is **estimated replay**, not measured E2E. Actual E2E includes audio loading,
GPU admission/model load/release and cloud; context ranking is precomputed.
Per-clip model release makes that measurement cold, not warm. Guard source
hashes identify new-run concurrency behavior; old lock-contention tails remain
in their original run.

Optional acoustic integration is a **separate experimental policy**, off by
default. `route(..., verified_spans=...)` accepts `VerifiedSpan(start,end,heard,
selected=None,resolved=True)` records only when offsets and heard exactly match
the raw transcript. Selected spellings must be context terms. Only matched
spans veto their candidates/confidence; unrelated uncertainty still routes.
`Verification(spans, policy)` renders accepted spellings while retaining raw
heard in `last_result`. These are frozen-policy heuristic decisions, not
calibrated acoustic confidence. Teacher forcing measures P(text|audio), including
Whisper's language prior. The research hard-veto policy regressed balanced TEST;
no zero-FA or guaranteed-correctness claim is made.

The factory's optional `verifier(audio, heard, ranked_ctx, local_engine)` borrows
the loaded local engine inside a short session and must return `Verification`
with the explicitly supplied `acoustic_policy` label. A verifier failure falls
back to ordinary routing. The session exits before network. Researchers own
thresholds/adaptation to their exact frozen policy; this module invents none.

## Measured checkpoint

Initial DEV old-unranked-cloud diagnostic: 19/66 lexical targets, FA 7 versus
raw FA 6; 25/55 hard clips routed. One of ten zero-WER controls would route but
had no old cloud cache, so unchanged control output is not a cloud-safety result.
Final ranked DEV compared 22 gate/merge variants with routing <=60% and zero new
word errors on zero-WER controls. Frozen before TEST: lexical 15/66 (raw 0/66),
FA 5 (raw 6), WER 17.02% (raw 18.44%), routing 20/55. Ten controls: zero routed,
zero changes, WER 0, FA 0. Policy:
`D:/contextvoice-data/runs/s2-hybrid/dev-final-ranked-gates-v1/policy.json`.
Acoustic hooks do not change this original frozen baseline.

Actual ranked balanced TEST55: 24/58 targets (raw 0/58), FA 1 (raw 0), WER
15.52% (raw 16.86%), 30/55 routed, 25 successful cloud calls and five failures
with heard kept. TEST ten controls: one routed, normalized WER 0 and FA 0.
Hard-clip serial replay estimate p50/p95/p99: 12.32/62.45/72.39 s, including real
cloud client contention/provider tails; CPU route p50/p95: 9.31/27.37 ms.
Results: `D:/contextvoice-data/runs/s2-hybrid/balanced-ranked-test-guard2-v1`.
Old-unranked cached TEST is diagnostic: 26/58 targets, FA 2; it is not this run.

Actual cold E2E: six public clips outside the published cohorts, selected from
saved routing decisions (three routed, three local only), with lexical pre-clip
ranking prepared. Completed-call wall p50/p95/p99: **12.05/32.64/32.70 s**.
Local-only cold p50/p95: 4.89/5.27 s; routed p50/p95: 32.43/32.68 s.
One cloud call succeeded, two failed and kept heard. One additional GPU admission
failed before ASR/cloud; the remaining three IDs completed in a separate batch,
without recalling completed cloud keys. That failed admission is reported
separately and excluded from the six completed-call latency percentiles.
Neither warm latency nor the 1.5 s goal was established.
Results: `D:/contextvoice-data/runs/s2-hybrid/public-e2e-cold-combined-v1`.
Provider/tier metadata was not exposed by these loaded engine versions. Future
runs capture optional request latency/provider/tier fields when exposed; no
completed public requests are repeated to backfill them.

Actual ranked fresh TEST219: **92/237 targets** (raw 0/237), FA 4 (raw 3),
WER **12.91% versus raw 11.28%**, 142/219 routed (64.84%), 118 successful cloud
calls and 24 failures with exact heard/output metrics preserved. All hybrid FA
is known despite cloud failures. Twenty zero-WER controls: one routed, FA 1,
seven word errors, WER 1.60% (raw 0). The DEV control constraint did not transfer.
Thirty formatting clips remain separate: 12/42 targets (raw 9/42), FA 7 (raw 6),
WER 7.39% (raw 9.43%), five routed. Hard-clip estimated serial replay p50/p95/p99:
3.17/30.75/60.86 s; CPU route p50/p95: 5.29/30.06 ms.
Results: `D:/contextvoice-data/runs/s2-hybrid/fresh-ranked-test-guard2-v1`.
Old-unranked cached fresh is diagnostic: 116/237 targets, FA 6, WER 13.19%;
different cloud inputs/timeouts/versions prevent a causal ranking comparison.

Final `s2-hybrid` ledger: **$0.616012 recorded/reserved**, within $1.50 cap:
$0.098476 settled and $0.517536 conservatively reserved for 30 unresolved
requests. No provider retries, new dependencies, or changes to frozen suggestion
sources. Final 27 focused hybrid/root integration tests pass; original routing
and output equivalence checked on all 334 cached rows with acoustic disabled.
The original router is opt-in: fresh WER/control regressions and cold/cloud
latency prevent recommending it as the default. Further changes need a new
policy/cohort; no TEST tuning was performed.
