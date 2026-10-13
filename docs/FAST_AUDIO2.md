# Fast audio tiers, sprint 2

Optional engine: `contextvoice.asr.fast_audio.FastAudioEngine`. Importing it sends
nothing. Calls require `allow_cloud=True`, use only `llm.chat`, tag
`s2-fast-audio`, cumulative cap **$2**, one request, no retry. Unknown models or
tariffs remain refused by the shared guard. No new dependencies or GPU use.

```python
from contextvoice.asr.fast_audio import FastAudioEngine, repair_crop

engine = FastAudioEngine("google/gemini-3.1-flash-lite-preview", allow_cloud=True,
                         prompt="short", max_context_terms=16)
full = engine.transcribe(mono_float32_16k_audio, ranked_context)
# Optional: raw is a SAVED local Transcript with genuine word times.
repaired, details = repair_crop(engine, mono_float32_16k_audio, raw, ranked_context)
```

`full` prompt uses bounded summary/48 terms; `short` uses 16 ranked terms and a
short instruction; `--max-terms 48` tests a compact prompt with broader ranked
coverage. `crop` transcribes at most one uncertain span with +/- one
second of audio, expanding to complete words and two anchor words on each side.
The frozen code suggestion generator supplies uncertainty, with a low-confidence
word fallback. No reference labels enter selection, prompts or crop decisions.
Missing/misaligned times skip cropping. Only unique, ordered, unchanged anchors
permit a narrow merge; otherwise the original transcript is retained. Other
characters remain exact. A merged result has **no word times**: the cloud does
not supply them. This conservative policy sacrifices boundary-span coverage.

## Run

Use `D:/contextvoice-data/venv/Scripts/python.exe`, set `PYTHONPATH` to this
worktree's `src` and `CONTEXTVOICE_ENV=C:/Users/senni/contextvoice/.env`.

```powershell
python scripts/asr_fast_s2.py `
  --ready D:/contextvoice-data/runs/s2-hard-human/READY_BALANCED_TECHNICAL.json `
  --contexts D:/contextvoice-data/runs/s2-ranking/balanced-technical-v1-actual-embedding-r3/ranked-64/contexts `
  --out D:/contextvoice-data/runs/s2-fast-audio/NEW-run-name `
  --split dev --selection D:/contextvoice-data/runs/s2-fast-audio/dev20-controls10.json `
  --model google/gemini-2.5-flash-lite --variant short --allow-cloud
```

The runner reuses saved Whisper hypotheses. It selects source-balanced DEV20
hard clips plus 10 controls before inference. TEST requires `--policy` with
`frozen_before_test`, exact `params`, and `source_sha256` from a DEV policy.
`--limit 0 --controls 10` selects all balanced TEST hard clips plus controls;
fresh uses its separate READY marker and ranking directory, with 20 controls.
Never reuse an output directory. Errors retain the selected target denominator,
zero hits/empty-output WER and unknown FA. Three consecutive failures or the
budget/deadline stop further calls; remaining selected clips remain errors.

Outputs: `hypotheses.jsonl`, `scores.jsonl`, `summary.json`, `policy.json`,
`matched-baselines.json`, `READY.json`, all on D:. `--baseline PATH` adds saved
cloud or Luna outputs; Luna selects production/luna rows and scores its corrected
text. All scoring uses the entire fixed FA inventory. Hard/control aggregates
are separate. Latency includes encode, client/network, and any guard wait;
cropped latency excludes the already saved local ASR stage.

## Catalog checked 2026-10-13

Primary sources: [model catalog](https://openrouter.ai/api/v1/models) and each
model's `/api/v1/models/<id>/endpoints`, saved under the run directory. All four
models below support input audio, max_tokens, reasoning, response_format,
structured_outputs and temperature. USD per million text input/audio input/output:

- `google/gemini-2.5-flash-lite`: 0.10 / 0.30 / 0.40; reasoning disabled.
- `google/gemini-3.1-flash-lite-preview`: 0.25 / 0.50 / 1.50; minimal effort.
- `google/gemini-3.5-flash-lite`: 0.30 / 0.30 / 2.50; minimal effort.
- `google/gemini-3.8-flash`: 0.75 / 0.75 / 3.75; low effort.

The shared guard checks endpoint tariffs too, including higher priority rates.
It keeps existing known-priced routing; no service-tier override. The root's
4f67aee update exposes HTTP request latency and safe provider/service-tier labels;
new runs record them separately from full client latency, leaving missing values
null. Observed TEST routes include Google AI Studio/flex for 3.1 Lite and
Google/default for 2.5 Lite. Two initial short runs used the pre-a23e177 held-lock guard;
their `guard-version.json` preserves that label and their contention tails.
Later processes use the atomic-reservation guard and record its source hash.

## Measured outcome

Keep 3.1 Lite as an explicit speed option; keep the existing 3.8 quality default.
Do not promote 2.5 Lite for automatic transcription: it sometimes echoes context
keywords, creating severe false insertions. These are combined model/prompt/context
policies, not isolated model comparisons.

- **3.1 short16 balanced TEST55:** 45/58 targets, FA4, WER0.13559; client
  p50/p95 **1.667/9.561 s**, HTTP **1.280/1.545 s**. Saved 3.8: 40/58,
  FA3, WER0.15522, client2.143/10.434 s. Ten separate controls:10/10,FA0.
- **3.1 short16 fresh TEST219:** 156/237 targets, FA6, WER0.14274;
  client **1.567/2.083 s**, HTTP **1.311/1.610 s**, all219 successful.
  Saved 3.8:172/237, FA6 on218 successes plus one unknown failure,
  WER0.13418, client2.539/6.578 s. Separate20controls:23/24,FA1.
- **2.5 full48 / short48:** balanced43/58,FA54 / 45/58,FA75;
  fresh125/237,FA23 / 131/237,FA158. Fresh client median~1.22 s.
- **Cropped2.5 DEV:** no hard targets recovered (0/21), FA0;14 cloud calls
  over20hard+10controls. Safe merges often preserve or edit unrelated words.
  No cropped TEST promotion or invented cloud word timings.

Nine DEV policies used the same source-balanced20hard+10controls. Three policies
were frozen before their TEST calls; six complete runs used exactly matched55/219
hard clips and separate10/20controls, excluding30formatting clips. All new TEST
calls succeeded; no retries. Balanced is source-disjoint **REPLAY**; fresh is
strict original TEST. Both are ASR-error-conditioned stress sets, not population
accuracy. Saved Luna hard results:19/58,FA1 balanced;114/237,FA12 successful,
two failures fresh. Full fixed FA inventory used throughout.

Results: `D:/contextvoice-data/runs/s2-fast-audio/RESULTS.json` plus each run's
READY/summary/matched-baselines. Tag accounting **$0.215454** including
**$0.101914** unresolved reservations from six slow3.8 DEV timeouts; cap$2.
Five focused offline tests and Ruff pass. No dependencies added.
