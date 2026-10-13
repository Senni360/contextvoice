# Optional cloud ASR

`contextvoice.asr.cloud` provides `OpenAITranscribeEngine` and `GeminiAudioEngine`.
Both implement `transcribe(mono_float32_16k, ctx=None) -> Transcript`. Construction
requires **`allow_cloud=True`**; importing the module and having a key do not opt in.
The application owner must retain the existing `PipelineOptions.allow_cloud` gate
and pass it to the selected engine. The default pipeline remains local.

Audio and bounded context summary/weighted keywords leave the device when enabled.
Raw context snippets, term source paths and reference/target labels are not sent.
Responses contain text only: `words=[]`, `nbest=[]`; no word timestamps or confidence
are invented. Fusion requiring word timing needs a separate path; direct cloud text
is usable as ASR. Cloud failure raises a safe error and never silently falls back.
Empty input returns empty text without a call. Clips are capped at 120 seconds;
long recordings must be split explicitly. Timeout defaults to 60 seconds; no retries.

## Provider contracts (verified 2026-10-13)

- [OpenAI Transcriptions API](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create):
  multipart WAV, JSON text result, optional `prompt`/`language`. Default
  `gpt-transcribe` also supports repeated `keywords[]`. The supported older
  `gpt-4o-transcribe` / `gpt-4o-mini-transcribe` variants receive spellings in
  `prompt`, without the newer keywords parameter. Uses existing `OPENAI_API_KEY`;
  missing key skips benchmarks and refuses transcription before dispatch.
- [OpenRouter audio input](https://openrouter.ai/docs/guides/overview/multimodal/audio):
  Chat Completions messages contain text plus base64 `input_audio` with `format=wav`.
  [Google audio understanding](https://ai.google.dev/gemini-api/docs/audio) documents
  transcription and WAV support. Default `google/gemini-3.8-flash` was listed with
  audio input in the public [OpenRouter catalog](https://openrouter.ai/api/v1/models).
  Availability and provider routing are checked by the shared chat client.

Gemini uses **only `contextvoice.llm.chat`**, fixed tag `s2-cloud`, cumulative tag
budget at most **$4**, and the existing global $20 ledger. Its multimodal accounting
dependency is owned by the model worker; the pre-sprint text-only client cannot run
Gemini audio. OpenAI uses the dedicated ASR endpoint, has no OpenRouter ledger cost,
and has not been called when the key is absent. `last_usage` / `last_cost_usd` provide
the most recent result; OpenAI cost is unknown rather than invented.

## Run a bounded comparison

From the integrated checkout, using the shared venv:

```powershell
$env:PYTHONPATH = "$PWD/src"
$env:CONTEXTVOICE_ENV = 'C:/Users/senni/contextvoice/.env'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/asr_cloud_benchmark.py `
  --manifest D:/contextvoice-data/datasets/s2-tech-human-100/manifest.jsonl `
  --dataset mit --split test --limit 20 --allow-cloud `
  --compare-local-hints --out D:/contextvoice-data/runs/s2-cloud/mit-test20-v1
```

Use `--cloud-only` when eval already owns matching local hypotheses. Use
`--cloud openai` to exercise GPT-Transcribe only after a key exists. `--model`
selects a compatible provider model explicitly. No new dependencies are required.

Selection is deterministic manifest order after split filtering. Outputs include
`hypotheses.jsonl` in the `contextvoice.sprint2.hypothesis.v1` interchange,
`scores.jsonl`, and `summary.json` with selected IDs, audio hashes, manifest hash,
shared-client source hash and latency scope. Output directories must be new and
under the data root. All selected input files are checked before paid calls.
The initial recommended batch is 20, hard maximum 50 per invocation. A spend refusal
stops further cloud dispatch; remaining rows are explicit failures. TermAcc and WER
retain failed-row denominators; FA is unknown when calls fail. Successful latency
alone contributes to p50/p95. The full eval harness supplies paired context views.

The local round holds `WhisperEngine.session()` / shared GPU lock after cloud work,
releases the model afterward, and records setup time separately. `whisper` is plain;
optional `whisper-context` uses the same context bundle. Their warm timings exclude
GPU wait/model load; cloud timing includes encoding, network and spend-lock wait.
These are ASR-stage measurements, not end-to-end application latency.

Offline check:

```powershell
& D:/contextvoice-data/venv/Scripts/python.exe -m pytest tests/asr/test_cloud.py `
  --basetemp D:/contextvoice-data/tmp/s2-cloud-unique-run -q
```

Live OpenAI accuracy/latency is unmeasured without the key. Cloud words/timing,
streaming, long-recording chunking, pipeline/CLI selection and warm product latency
are separate integration work. Public speech benchmarks do not establish private
coding-dictation quality.

Gemini requests low reasoning effort rather than disabling reasoning: the current
3.8 endpoint requires it. See [Google thinking levels](https://ai.google.dev/gemini-api/docs/thinking).
After three consecutive cloud failures, the benchmark marks remaining rows as
skipped errors without dispatch. Failed or interrupted experiments remain separate
from successful cohorts and are not promoted to accuracy evidence.

## Balanced hard technical run

`scripts/asr_cloud_s2.py` runs Gemini only, without GPU work, from an immutable
technical manifest and source assignment frozen before cloud inference. It accepts
the paired evaluator's exact dataset label (`hard-human`) and split, requires the
full fixed FA inventory, and saves portable v1 hypotheses under the actual backend
`google/gemini-3.8-flash`. Only bounded pre-clip context is sent; reference and
target labels are used solely for scoring. Outputs include `policy.json`, incremental
`summary.json`, `hypotheses.jsonl`, `scores.jsonl`, and `READY.json`.

The new fixed `s2-hard-cloud` tag has a **$2 cumulative cap**, across TEST/DEV and
all invocations. It does not alter the old `s2-cloud` ledger or its two unresolved
reservations. Summaries distinguish settled cost, unresolved reserved cost, and
their total. Three consecutive failures stop dispatch; failed/skipped rows retain
all target/WER denominators and unknown FA. Skipped rows have no measured ASR
timing. Client p50/p95 include encoding, network and spend-lock wait, exclude audio
loading, and use successful requests only. No automatic retry or local ASR occurs.

```powershell
$env:PYTHONPATH = 'C:/Users/senni/contextvoice-wt/s2-cloud/src'
$env:CONTEXTVOICE_ENV = 'C:/Users/senni/contextvoice/.env'
& D:/contextvoice-data/venv/Scripts/python.exe scripts/asr_cloud_s2.py `
  --manifest D:/contextvoice-data/datasets/IMMUTABLE/technical-lexical-manifest.jsonl `
  --source-assignment D:/contextvoice-data/datasets/IMMUTABLE/source-assignment.json `
  --fa-inventory D:/contextvoice-data/datasets/IMMUTABLE/fa-inventory.jsonl `
  --selection D:/contextvoice-data/runs/s2-eval/CONFIRMED-selection.json `
  --dataset hard-human --split test --limit 250 --allow-cloud `
  --out D:/contextvoice-data/runs/s2-cloud/IMMUTABLE-test-v1
```

Replace `IMMUTABLE` with the exact balanced publication; do not infer its split
from previous mutable READY files. Prior ContextVoice-exposed speech reassigned
to TEST is replay evidence; fresh incoming sources must be reported separately.
For confirmed subsets, `--selection` freezes `{dataset,manifest_sha256,split,ids}`.
Dataset must exactly equal the published raw cache key (v003: `hard-human`).
The runner rejects mismatched hashes/labels, duplicate IDs, IDs outside the split,
and implicit truncation before any paid request. It emits IDs in the confirmed order.
Pair saved LOCAL and CLOUD through `eval_sprint2.py --backends
whisper,google/gemini-3.8-flash --hypotheses LOCAL --hypotheses CLOUD
--fa-inventory PUBLISHED_JSONL`; this replay makes no fresh ASR calls.

## Matched real-speech result (2026-10-13)

Balanced technical TEST **source-disjoint replay**, 55 clips: Gemini 40/58 exact
targets (68.97%), full-inventory FA 3, WER 174/1121 (15.52%), 55 successful / 0
failed. Matching saved Whisper raw/conservative production outputs: 0/58, FA 0,
WER 189/1121 (16.86%). Cloud client p50/p95 2.143/10.434 s (n55, encoding +
spend-lock wait + network; not E2E). This error-conditioned set is not population
accuracy or an unseen blind test: 94/110 balanced-pool audio clips were previously
CV-scored (72 same IDs + 22 relabeled), and 16 new audio clips have seen sources;
four speakers overlap DEV/TEST. The cloud policy was fixed before TEST.
Cost $0.02295525 settled, $0 unresolved reserved on the new cumulative $2 tag.
Evidence/run inputs: `D:/contextvoice-data/runs/s2-cloud/balanced-technical-v1-test-cloud-v1/READY.json`.
The run above used that publication's exact technical manifest, source assignment,
and FA inventory with `--split test --limit 250`; no Whisper rerun or recovery retry.
Unchanged-policy DEV55: 35/66 targets (53.03%), FA 8, WER 186/987 (18.84%), all
55 successful, client p50/p95 2.247/5.679 s. Matching local DEV: 0/66, FA 6,
WER 182/987 (18.44%). Thus cloud worsened DEV WER/FA while recovering targets.
DEV evidence: `D:/contextvoice-data/runs/s2-cloud/balanced-technical-v1-dev-cloud-v1/READY.json`;
TEST + DEV cumulative cost $0.0499458 settled, $0 unresolved reserved.

Fresh original TEST technical holdout219 (four new lectures/three new lecturers):
Gemini 172/237 targets (72.57%), WER 658/4904 (13.42%), 218 successful / 1 failed.
Full-inventory FA 6 observed on successful rows; overall FA unknown for the failed
row. Matching raw/conservative local: 0/237, FA 3, WER 553/4904 (11.28%). Cloud
recovered targets but worsened WER and observed FA. Client p50/p95 2.539/6.578 s
(n218 successful); local saved warm ASR .461/.637 s (n219). These are ASR scopes,
not E2E. Cloud controls are unmeasured. Fresh source/speaker/family holdout is still
local-ASR-error-conditioned, not population accuracy. Fresh cost $0.1806705;
cumulative hard tag $0.2306163 settled, $0 reserved. Evidence:
`D:/contextvoice-data/runs/s2-cloud/fresh-performance-v1-test-cloud-complete-v1/READY.json`.
One transient Windows summary-write error interrupted after209 saved rows; only
the ten unattempted clips ran in an explicit `--offset 209 --limit 10` continuation.
The complete artifact preserves all measured rows and timings; no paid retry.

On all 50 MIT algorithms TEST clips, Gemini recovered 46/51 exact target terms
with WER 134/1028 (13.04%); matching plain Whisper recovered 50/51 with WER
25/1028 (2.43%). Cloud succeeded on 48/50; both failures retain target/WER
denominators. FA was zero among successful cloud calls and unknown overall;
local FA was zero. Cloud successful ASR p50/p95 was 12.804/29.034 seconds (n48,
encoding + shared ledger wait + network); local saved warm ASR was .472/.856
seconds (n50, excludes model load/GPU wait). This is not E2E product latency.
Cloud was worse and slower on this cohort. Initial20 is a subset, not independent
evidence. Tag cost was $0.057388 recorded/reserved ($0.009172 settled, two
unsettled reservations). OpenAI remains unmeasured because its key was absent.
Canonical evidence: `D:/contextvoice-data/runs/s2-cloud/mit-test50-v1/`, discoverable
through `D:/contextvoice-data/runs/s2-cloud/READY.json`. No recovery retries were used.
