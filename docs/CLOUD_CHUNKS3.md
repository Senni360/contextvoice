# Experimental OpenRouter batch cloud chunks

`CloudChunkEngine` adapts OpenRouter word timestamps to the existing
`StreamingSession`. This is overlapping **batch cloud chunks**, not provider
realtime audio or WebSockets. No GPU/model construction is needed. Product owns
selectable UI integration; do not promote the default from this experiment.

```python
from contextvoice.asr.cloud_chunks import CloudChunkEngine
from contextvoice.app.streaming import StreamingSession, StreamingConfig

engine = CloudChunkEngine(allow_cloud=True, language=None)
session = StreamingSession(engine, config=StreamingConfig(chunk_s=3.0))
session.push(mono_float32_16khz_audio)
result = session.stop(timeout_s=45)
closed = session.wait_closed(timeout_s=25)
# Do not reuse engine until closed is True. Cancelled calls can still be billed.
```

Constructor keywords: `model="elevenlabs/scribe-v2"`, `allow_cloud=False`,
`language=None`, `http_client=None`, `timeout_s=20`, `max_audio_seconds=90`,
`max_tokens=1024`, `hints=False`, `hint_policy=None`, `max_keyterms=32`,
`missing_timestamps="provisional"`, `tag="s3-cloud-stream"`, `budget_usd=2.0`.
Budget is a cumulative tag ceiling, enforced by shared `llm.chat`. The $2 worker
ceiling cannot be raised through this constructor.

All paid requests use `contextvoice.llm.chat(endpoint="audio/transcriptions")`
with `response_format="verbose_json", timestamp_granularities=["word"]`.
The shared guard must include `ChatResult.audio_metadata` (main b0eabbb).
There are no direct provider calls. Audio is bounded PCM mono16k WAV. The
conservative 8500-token request policy is an estimate, not measured tokenization.
Language None omits the language hint; English is never forced by default.

`engine.session()` creates one owned HTTP client and closes it even after a
failure. StreamingSession enters it on its owner thread. Nested engine sessions
reuse that client. A supplied `http_client=httpx.Client(...)` stays caller-owned
and must be closed after all streams drain. The engine serializes its calls.

Words use actual provider timing, with finite, monotonic starts/ends inside the
audio duration. The normalized word list must cover the full returned text.
Missing timestamps remain provisional until Stop; `missing_timestamps="error"`
instead rejects them. If timestamps disappear after a prefix commit,
StreamingSession fails safely. No alignment is synthesized. Missing confidence
uses the existing WordHyp convention 1.0, **not** calibrated certainty; the
aggregate `confidence_provided_words` makes that distinction explicit.

Scribe hints are unsupported and omitted. Other models may use an explicit
reviewed `HintPolicy` through supported OpenRouter provider.options fields;
only bounded ranked terms are sent. No raw context snippets or app transcripts
are used as hint text here. Context must be strictly prior and is frozen by
StreamingSession. Failed responses raise fixed safe messages, without provider
response bodies. `last_metadata` contains aggregates only; transcript repr hides
private text and words. Do not print inherited Transcript/WordHyp objects.

Offline validation: 31 owned tests passed, including opt-in, transport, timing bounds,
full word coverage, missing timestamps, owned/caller HTTP lifetime, error privacy,
hint ranking, size refusal, actual StreamingSession protocol integration,
in-flight cancellation/client draining, frozen selection and real pacing-clock
behavior. With streaming/transport/shared-STT dependencies: 123 passed. Ruff clean.

Initial real probe: 5 seconds from the copied DEV corpus, Scribe returned 16 valid
word timestamps; client wall 1365.6ms, HTTP 1172.4ms, encoding 0.72ms. One serial
request, automatic language detection, $0.00015278 recorded cost. This is batch
probe timing, not Stop-to-text, composer delivery, or accuracy evidence. Private
probe output is saved only under D:\contextvoice-data\runs\s3-cloud-stream.

Sources: [OpenRouter STT API](https://openrouter.ai/docs/api/api-reference/stt/create-transcription),
[Scribe catalog](https://openrouter.ai/elevenlabs/scribe-v2). Public models API
discovery saved under D:; Scribe, Microsoft MAI2 and OpenAI Whisper models appeared
as audio-to-transcription models. Catalog appearance does not prove timestamps
or hint support.

## Paced real replay results

Twelve unique copied recordings, 128.34 seconds total (4.41–27.24s), replayed at
actual audio time in 100ms capture blocks, **one clip at a time**, no queue or GPU.
Model/policy fixed before TEST: Scribe v2, language auto, chunk3s/holdback1s/
overlap0.6s, no hints and no correction. All requests went through the shared
guard. Every one of 48 replay calls returned validated timestamps; all 12 clips
completed and workers drained. 49 calls including the initial probe recorded
$0.008459 under the worker tag, below the $2 ceiling. This is recorded ledger
cost, not an independently reconciled provider invoice.

Stop means last paced sample pushed → `StreamingSession.stop()` returned text,
including any in-flight inference and tail validation/encoding/guard/upload/HTTP.
It **does not measure composer-editable delivery or a physical microphone**.
DEV6: **1389.967 / 1906.938ms p50/p95**. TEST6:
**1153.801 / 1366.108ms p50/p95**. All12 combined:
1153.801 / 1902.249ms. Percentiles use NumPy's linear interpolation; with six
clips they are descriptive small-sample numbers, not a population SLA.

Each split has two English, two Dutch/mixed and two unknown heuristic-language
items. DEV language p50/p95 ms: English1100.243/1104.352,
Dutch1463.867/1866.147, unknown1785.171/1884.213. TEST:
English1355.701/1374.434, Dutch/mixed1125.092/1138.884,
unknown1062.620/1156.730. These are strata from unchecked app-text heuristics,
not listened language truth: the two TEST Dutch/mixed items produced four `nld`
and six `eng` windows. No language correctness claim follows from this.

Selection prefers existing U-eval IDs, then provisional control flags, then ID;
it never reads hypothesis quality. Initial DEV6 and TEST4 used a 6–30s duration
filter. No TEST unknown items qualified, so two additional unknown items used
a separately frozen 1–30s filter before any of their requests. All attempts are
retained. Ten of12 have provisional easy/control flags; none is user-confirmed.
This control-enriched small cohort does not characterize the full716 corpus.

Replay HTTP p50/p95:890.52/1206.11ms; per-call client1117.91/1614.53ms;
encoding0.81/1.41ms. Maximum window12.22s and size-policy bound2391.
Median audio already committed at Stop:36.5%; median final window5.52s.
Maximum capture scheduling lag34.47ms. No artificial ASR delay or compressed
audio clock was used.

**Not measured:** WER, TermAcc, genuine wrong changes, physical mic,
composer delivery, correction quality, or hint effectiveness. T3 sent text is
never a reference. User-gold review remains pending. Keep this experimental and
selectable; these latency measurements do not justify changing the default.

Run with the shared Python and environment in PowerShell:

```powershell
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
$py='D:\contextvoice-data\venv\Scripts\python.exe'
$run='D:\contextvoice-data\runs\s3-cloud-stream'
& $py scripts/cloud_chunks_replay.py --split dev --out "$run\dev-new" --allow-cloud
& $py scripts/cloud_chunks_replay.py --split test --out "$run\test-new" --allow-cloud
& $py scripts/cloud_chunks_replay.py --split test --language-groups unknown --min-seconds 1 --out "$run\test-short-unknown-new" --allow-cloud
```

Private outputs: `$run\dev-v1`, `$run\test-v1`, and
`$run\test-short-unknown-v1`, each with immutable `frozen.json`, durable
`records.jsonl`, and aggregate `summary.json`. Recompute timing aggregates offline:

```powershell
$records=@("$run\dev-v1\records.jsonl", "$run\test-v1\records.jsonl", "$run\test-short-unknown-v1\records.jsonl")
& $py scripts/cloud_chunks_summarize.py --records $records --out "$run\aggregate-recomputed.json"
```

Saved output rows expose `id, arm, engine_family, reference_exclude_families,
split, text, status, client_latency_ms, latency_kind` for U's gold workflow.
The `elevenlabs` family must be excluded from any silver reference used to
evaluate this path. This worker creates no silver labels/votes.
Four measured clips currently overlap the40-clip review pack. One-command
**offline** user-gold scoring after the user fills the pack (main-owned script):

```powershell
& $py scripts/eval_user_bakeoff_gold.py --records $records --output "$run\gold" --skip-memory
```

The actual pack smoke completed with0 gold answers,3 saved files,24 arms
(including pack variants), no network calls and memory ingestion skipped.
Root/U owns the broader one-command scoring plus explicit-review-only memory
workflow. These records are automatically discoverable there as well.

No new dependencies or shared-file changes requested. Engine98a0324 is already
reviewed on main. Product owns server/desktop/fork selection and composer timing.
