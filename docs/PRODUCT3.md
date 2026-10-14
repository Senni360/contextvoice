# Sprint 3 product integration

Current defaults remain local Whisper, conservative fusion, no resolver, no cloud.
User-gold safety, genuine wrong changes, physical microphone latency, and a winning
agent mode are **not measured**. Multi-engine agreement is silver only. T3 sent
text is unchecked context, never a label or a learning event.

## Integration contract

`PipelineOptions` adds `output_mode=plain|raw|corrected|agent`,
`proposal_gate=none|phonetic|acoustic`, `asr_model`, `project_lexicon`, and
`personal_memory`. Existing plain/annotated/JSON formats remain available.
`PipelineResult` retains the original ASR text in `raw`, accepted result in
`corrected`, gate decisions (including rejected spans) in `proposals`, and W
annotations in `agent`. JSON can contain private text; store it only under D:.

CLI `transcribe --output raw|corrected|agent`, desktop `--output` and HTTP
`POST /transcribe?output=raw|corrected|agent` select delivery. Server
`--output-mode` controls its default text field. Explicit output selection never
changes the server's engine, cloud permission, or correction policy.

The proposal gate compares the resolver proposal with the original ASR, not an
already modified fusion transcript. It retains heard text on gate errors and
sanitizes warnings. Acoustic gating uses the worker's GPU-locked bridge. It cannot
be combined with the legacy acoustic augmentation stage. This is an engineering
safeguard, not a gold-proven safety claim.

`--asr openrouter --asr-model <catalog-id> --allow-cloud` uses
`contextvoice.asr.openrouter_transcribe.OpenRouterTranscribeEngine` with the shared
spend guard. `--model` independently selects text correction. No direct-provider
keys or APIs are added. The old direct `openai-transcribe` alias is disabled.
`--fusion lexicon` selects the heard-first T candidate generator;
`--project-lexicon` adds the T project symbol collector.

These adapters lazy-import worker modules after the lead integrates their commits.
No worker branches are merged into this worktree. Missing optional gate verification
keeps the heard text; explicit missing agent output returns unavailable.

## Commands (after lead integration)

```powershell
Set-Location C:\Users\senni\contextvoice
$env:PYTHONPATH="$PWD\src"
$env:CONTEXTVOICE_ENV='C:\Users\senni\contextvoice\.env'
$python='D:\contextvoice-data\venv\Scripts\python.exe'
& $python -m contextvoice.cli serve --port 8765 --fusion lexicon --project-lexicon
# Explicit cloud text proposal, gated before delivery:
& $python -m contextvoice.cli serve --port 8766 --resolver generative --model openai/gpt-6.1-sol --allow-cloud --proposal-gate phonetic --output-mode agent
& $python -m contextvoice.cli desktop --server-url http://127.0.0.1:8766 --output agent --paste
```

The desktop only pastes into the focused target and never presses Send.
Keep real recordings, replay output and personal memory under D:.

## Verification

Synthetic fixtures in `tests/product_s3` exercise output selection, rejected gate
proposals, fail-closed sanitization, lazy OpenRouter construction, explicit cloud
permission, HTTP mode selection, and default policy. They make no network/GPU calls.
No new dependencies or shared-file modifications.

Initial compatibility run: 406 passed, two obsolete direct-provider checks failed.
One failure now preserves its warm-model rejection contract; the remaining legacy
test explicitly expects loading the prohibited direct OpenAI adapter and needs a
lead-owned update. Real Stop-to-editable replay measurements are pending.
