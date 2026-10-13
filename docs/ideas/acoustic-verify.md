# Acoustic verification: frozen fresh validation

**Merge the opt-in adapter/evidence as experimental; keep disabled by default.
Reject the crop cloud path.** Original DEV thresholds/model settings unchanged.
Detailed derivation and balanced 28/58 result: [round1](acoustic-verify-round1.md).

## Fresh holdout

219 real clips / 237 missed targets, four new lectures / three lecturers. Frozen
pre-clip contexts, full FA inventory; error-conditioned stress set. Publisher
captions lack independent listening. Twenty raw-correct controls are separate.

| Policy | Targets | FA | WER |
|---|---:|---:|---:|
| Raw/conservative local | 0/237 | 3 | 11.28% |
| Saved code + Luna | 114/237 | 12 observed; 2 failures | 9.05% |
| Acoustic only | **139/237** | **14** | **7.85%** |
| Acoustic + saved Luna | **141/237** | **13** | **7.79%** |
| Earlier full Gemini | 172/237 | 6 observed; 1 failure | 13.42% |
| New crop hybrid | 139/237 | 14 | 7.85% |

Acoustic adds mean **309 ms**, p50/p95 289/410 ms, excluding admission/loading,
saved ASR/LLM. Local validation costs $0. Controls retain 24/24 targets but acquire
**FA1 and two word errors**. Recovery generalizes; precision does not. Augmentation
preserves Luna choices and falls back to raw/acoustic on its two failures.

## Crop hybrid: negative

Fixed .75 candidate / .35 content-word gate, accepted acoustic spans excluded;
only unresolved timed crops with 120 ms padding leave the device. Merge complete
exact context spellings only. The existing whole-cloud hybrid policy is unchanged.
DEV 10/55 routed; two of ten calls timed out; 12/66 FA6 unchanged. No tuning.

Fresh planned **25/219 clips (11.4%), 29 crops**; actual **13/219 (5.9%), 14 calls**,
six timeouts. Three consecutive failures stopped dispatch; 15 crops were skipped.
**Zero accepted cloud merges**. Failed/skipped calls retain local output; final
FA/WER are fully scored. Actual upload rate is failure-limited.

Composed mean 2.10 s, p50/p95 **0.76/12.20 s**, versus earlier cloud-only client
mean 3.08 s, p50/p95 **2.54/6.57 s** (all attempts). Composition adds saved warm
ASR to measured acoustic/cloud stages, excluding loading. Provider/run times
differ; Google flex successful crops take about 12 s. No gain, worse tails.

`llm.chat` tag `s2-x-acoustic`, cumulative $1 cap. DEV+TEST guarded accounting
**$0.12897015**, including **$0.1274454 unsettled reserves** for eight timeouts;
settled actual $0.00152475. No retries/reservation releases. New batches imported
main's ledger-lock fix. Provider/tier/request latency are saved.

## Opt-in API; lead owns shared flags

`stage.verify_local(audio, raw, ctx, local_engine, *, local_text=None)` borrows the
caller's short Whisper session. Returns `text`, redacted `status`, original-offset
`verified_spans`, `timings_ms`, `policy_id="s2-acoustic-v1"`, `confidence=None`, and
CPU-only `acoustic`. Raw-only is default; supplied local choices are preserved
then augmented. >30s/CPU/different-model inputs, errors, or unrepresented edits
retain exact previous text. Scores are heuristics, **not probabilities**.
Rejection means unresolved, never verified heard.

`bridge.hybrid_verifier(audio, raw, ctx, local_engine)` returns the hybrid's
`Verification`/`VerifiedSpan` contract. Release GPU before network. The lead has
commit **2f96823** and owns disabled CLI/server flag wiring; no shared app edits
here. Preserve existing `--decision` behavior.

Reproduce: `scripts/acoustic_verify_round2.py --output NEW-D-DIR`, shared D: venv,
worktree `src` on `PYTHONPATH`. D: artifacts: `runs/s2-x-acoustic/fresh-round2-v1`
and `crop-hybrid-{dev,fresh}-v1`. Adjacent round2 JSON preserves metrics/protocol.
Consumed freezes cannot be rerun. **281 tests and Ruff pass**; cached policy
equality holds for all 65 balanced outputs. No new dependencies.
