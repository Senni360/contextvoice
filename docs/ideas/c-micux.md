# c-micux — T3 mic fork UX (sprint 3)

Worker branch: `w/s3-c-micux` (ContextVoice docs + `/v1/stream/partial`).
Fork branch: `contextvoice-s3-ux` at `D:\contextvoice-data\t3code-fork`.

## What shipped

- **Live partial text** while recording via streaming push + `GET …/partial` polling;
  interim text in the mic status strip, cleared on Stop. Mock partials when the
  bridge exists but Stop must batch-transcribe.
- **Agent output review**: `[[cv:{"heard":"…","maybe":["…"]}]]` spans highlighted;
  Tab / click `[maybe: …]` accepts; Esc keeps heard; Shift+Tab or “keep for agent”
  leaves markers. Never auto-Send.
- **Stop→text latency** in the review panel (`stopToTextMs`, client wall clock).
- **Output mode** selector (plain/raw/corrected/agent) on the mic control.
- Vite bridge forwards `/contextvoice/v1/stream/*` to native `/v1/stream/*`.

## Run (fork, separate from installed T3)

```powershell
# ContextVoice server with incremental ASR (separate terminal; GPU window only)
Set-Location C:\Users\senni\contextvoice-wt\s3-c-micux
$env:PYTHONPATH = (Get-Location).Path + '\src'
python -m contextvoice.cli serve --host 127.0.0.1 --port 8765 --incremental-asr --asr whisper ...

# Fork dev (port offset from scripts/t3_mic.ps1 — do not collide with user app)
Set-Location D:\contextvoice-data\t3code-fork
$env:CONTEXTVOICE_MIC = '1'
$env:CONTEXTVOICE_PORT = '8765'
pnpm --filter @t3tools/web dev
```

Open the fork pairing URL in Helium. Mic appears on localhost primary environment only.

## Endpoint contract

See [docs/T3_MIC_STREAMING.md](../T3_MIC_STREAMING.md).

## Tests touched

```powershell
Set-Location D:\contextvoice-data\t3code-fork\apps\web
pnpm typecheck
pnpm test -- contextVoice
```

## Fork git

- Remote: `origin` → `https://github.com/pingdotgg/t3code.git` (upstream; push may fail).
- Sprint 2 mic commits on `contextvoice-sprint2`: `21738963` … `cb2d51e4`.
- Sprint 3 UX: branch `contextvoice-s3-ux` (local commits; push only if you own a fork remote).

## Notes

- Root `C:\Users\senni\contextvoice` is untouched; docs/server edits live in this worktree only.
- `product_stream.py` adds `/v1/stream/{id}/partial` and unified partial payloads on audio push.
