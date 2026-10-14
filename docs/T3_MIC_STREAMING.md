# T3 mic streaming contract (sprint 3 UX)

Browser mic UX uses incremental partial text while recording, then the same JSON
payload shape as `/transcribe` on Stop. Routes are mounted at both `/stream/*`
and `/v1/stream/*` on the ContextVoice loopback server.

## Start

`POST /v1/stream/start` with JSON body:

```json
{ "context_session": "<id from POST /context/session>" }
```

Optional desktop fields: `repo`, `t3_thread`, `follow_t3` (mutually exclusive with
`context_session`).

Response `200`:

```json
{ "stream_id": "…", "sample_rate": 16000, "cloud_correction": false }
```

Requires `--incremental-asr`. Otherwise `409`.

## Push audio

`POST /v1/stream/{stream_id}/audio?sequence={n}`

- Body: mono float32 PCM (`Content-Type: application/x-contextvoice-f32`) or WAV.
- `sequence` must match server `next_sequence` (starts at 0).
- Response includes partial transcript fields and the next sequence.

## Poll partial (optional)

`GET /v1/stream/{stream_id}/partial`

```json
{
  "stream_id": "…",
  "partial_text": "…",
  "stable_text": "…",
  "provisional_text": "…",
  "final": false,
  "status": "recording",
  "received_s": 1.2,
  "committed_s": 0.8,
  "metrics": {}
}
```

## Stop

`POST /v1/stream/{stream_id}/stop` → same JSON object as `/transcribe?output=json`
(including mode-specific fields like `agent`, `text`, `rich`, `decisions`).

## Cancel

`POST /v1/stream/{stream_id}/cancel` → `{ "status": "cancelled", … }`

## T3 Code dev bridge

The fork proxies:

- `/contextvoice/v1/stream/start`
- `/contextvoice/v1/stream/{id}/audio?sequence=`
- `/contextvoice/v1/stream/{id}/partial`
- `/contextvoice/v1/stream/{id}/stop|cancel`

When streaming routes are absent, the mic falls back to batch `/contextvoice/transcribe`.
In dev, a mock stream can show placeholder partial text until Stop, then batch transcribe.
