# Sprint 3 private dictation bakeoff

Worker `s3-u-eval`, branch `w/s3-u-eval`. All private artifacts live under
`D:\contextvoice-data\runs\s3-u-eval`; no audio or transcript belongs in git.
Cloud ASR uses only `OpenRouterTranscribeEngine`, which calls the shared
`contextvoice.llm.chat` guard with tag `s3-u-eval` and cumulative cap $7.

## Run

PowerShell in the integrated checkout:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
$py='D:\contextvoice-data\venv\Scripts\python.exe'
& $py scripts/eval_user_bakeoff.py select --arms D:/contextvoice-data/runs/s3-u-eval/arms.json
& $py scripts/eval_user_bakeoff.py run-dev --allow-cloud
& $py scripts/eval_user_bakeoff.py score
# Choose viable policies using dev only, then freeze before making any test call:
& $py scripts/eval_user_bakeoff.py freeze-test --test-arms <names>
& $py scripts/eval_user_bakeoff.py run-test --allow-cloud
& $py scripts/eval_user_bakeoff.py score
```

The arms JSON is a list with `name`, `transport=openrouter|whisper`, `model`,
`family`, `hints`, `reference_vote`, and optional `options`. Only documented
OpenRouter hint policies are allowed. All arms explicitly use language=None
(autodetection), including local Whisper, whose library default is English.
Hints run only on clips with actual prior context; unhinted ASR includes clips
without context. Selection keeps R's frozen date splits, caps duration, and
includes provisional controls without using transcript text as truth.

Calls run sequentially, never over the three-clip concurrency ceiling. Each
saved client wall time includes encoding, shared spend wait, HTTP/upload and
response handling, excluding file decode/resample/context loading. These are
batch ASR component timings; Stop-to-editable/composer latency is unmeasured here.
Local Whisper uses `gpu_lock()` and one warm model session per arm.

## Label and denominator policy

`app-original` uses Handy `transcription_text` (or original app text).
`app-post-processed` is the separate current-app baseline when available.
Neither votes for labels. T3 sent messages never become labels or learning data.
Contexts must be strictly preceding; no future fallback is synthesized.

Initial silver policy `independent-family-normalized-exact-v1` requires
whole-utterance normalized agreement from at least two independent engine
families and a strict majority of available family votes. Multiple model
versions give only one family vote; within-family conflicts abstain. Only
unhinted source outputs can vote. Derived/hinted/app outputs cannot vote.
Case-sensitive target spelling additionally requires two-family literal
agreement for a term already present in prior context.

Each scored source engine excludes its entire family. Derived paths exclude
their upstream engine families too. References carry source arms, families,
confidence-as-agreement, exclusions and reasons for abstention. Silver is
unsupervised agreement, not transcript truth or calibrated probability.

Failure/skip/missing outputs score as empty against available references, keeping
word and target denominators. Per-arm coverage and a common coverage intersection
are reported; wording can still differ by leave-family-out reference. Metrics:
literal TermAcc, normalized WER, disagreement, changes from raw app baseline,
inserted context terms and explicit language strata. Genuine wrong changes stay
unmeasured without semantic user adjudication. Language strata are heuristic
metadata (English, Dutch, mixed, unknown), not human language labels.

## One command after the user completes review

```powershell
& $py scripts/eval_user_bakeoff_gold.py
```

Defaults read the local `user-review/pack.json` and `reviews.json`, discover all
sprint-3 saved JSONL paths under `runs/s3-*`, and include every pack variant.
Only completed nonempty `actual_said` answers qualify as transcript gold.
Use `--records <files...>` to explicitly select saved runs if conflicting retry
outputs exist. The command makes zero cloud/GPU calls. It scores saved outputs
first, reports silver-to-gold agreement and language strata, then syncs explicit
review evidence to X's personal memory. Drafts and acceptance alone are not
transcript gold. Memory cannot influence the already-saved outputs.

Outputs: private `gold/summary.json`, `gold/scored.jsonl`, `gold/gold.jsonl`.
No completed answers means zero gold labels and null gold accuracy, never a
fabricated result. Missing X modules are reported explicitly; `--skip-memory`
performs only rescoring.

## Validation and results

Initial offline suite: 18 passed using synthetic fixtures, no network/GPU.
Real-recording metrics are pending execution; no gold or Stop-to-editable result
has been measured by this worker yet. Results will be appended after the run.
No added dependencies or requested shared-file edits.
