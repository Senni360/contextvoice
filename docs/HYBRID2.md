# Sprint 2 hybrid audio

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

## Measured checkpoint

Initial DEV old-unranked-cloud diagnostic: 19/66 lexical targets, FA 7 versus
raw FA 6; 25/55 hard clips routed. One of ten zero-WER controls would route but
had no old cloud cache, so unchanged control output is not a cloud-safety result.
Ranked DEV and frozen TEST results will replace this checkpoint below.
