# ContextVoice — Windows alpha

Local-first dictation for coding agents, with project context to help preserve
identifier spelling. Transcribe a recording, use the local browser console, or
hold a hotkey to dictate into a terminal. Clipboard delivery and LLM processing
are optional. Supply recent, relevant project context and review the result.

**Start with the [Windows quickstart](docs/QUICKSTART.md).** It uses the existing
Python 3.12 environment on D: (required for this Windows setup), checks the runtime
without inference, and keeps models, audio, caches and results out of the
repository. No API key is needed
for local ASR and fusion.

## First checks

From the checkout you intend to run, in PowerShell:

```powershell
Set-Location 'C:\Users\senni\contextvoice'
$python = 'D:\contextvoice-data\venv\Scripts\python.exe'
$env:PYTHONPATH = Join-Path $PWD.Path 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $python -m contextvoice.cli --help
& $python -m contextvoice.doctor --metadata-only
```

For a worker checkout, change only `Set-Location` to that worktree. Always set
`PYTHONPATH`: the shared editable installation can otherwise import main instead.
The doctor reads package/path/asset metadata; exit 0 means the inventory completed,
not that a model can transcribe. See [runtime diagnostics](docs/RUNTIME.md).

After the quickstart's storage setup and cached-model checks, use an existing
recording on D: (replace this example filename with yours):

```powershell
& $python -m contextvoice.cli transcribe 'D:\contextvoice-data\recordings\request.wav' `
  --repo 'C:\Users\senni\contextvoice' --device cpu --no-asr-hints `
  --fusion-mode conservative --output annotated
```

Annotated output is recommended when sending dictation to an agent: it preserves
surviving alternatives. The default is still plain. The first transcription loads
a model. CPU works without a CUDA setup but can be slow with Whisper
large-v3-turbo. The quickstart covers explicit CUDA selection,
Parakeet, desktop delivery, and a reusable local server. For the browser console,
start the server explicitly on port 8000 and open **http://localhost:8000/console/**:

```powershell
& $python -m contextvoice.cli serve --host 127.0.0.1 --port 8000 `
  --device cpu --no-asr-hints --fusion-mode conservative
```

Enter the repository path in the console; it is resolved on the server's machine.
Engine selection belongs to the server. The console needs bundled local web assets
and does not support token-enabled servers in this alpha. See the quickstart for
recording, copying, authentication, and optional warm residency.

## Defaults and permissions

Local Whisper ASR, **ASR hints off**, conservative fusion, no phoneme recognizer,
no decoder, no resolver, **warm residency off**, and plain text output. Context
can still supply fusion suggestions when ASR hints are off. Conservative fusion can restore some written
identifiers; it does not guarantee correct intent or spelling.

- `--asr-hints` opts into ASR biasing; it can insert identifiers never spoken.
- `--output annotated` exposes surviving alternatives. Desktop can prepend the
  interpretation note with `--include-system-note`; scores are not probabilities.
- `--paste` opts into clipboard replacement and Ctrl+V, without pressing Enter.
- `serve --warm-model` or local `desktop --warm-model` keeps ASR loaded after the
  first valid clip. CUDA holds the shared GPU exclusively, including idle time,
  until shutdown or failure/cancellation cleanup. Use an agreed exclusive slot
  and quit with Ctrl+C. Health checks do not load a model.
- `--allow-remote` opts into a non-loopback API listener/client; listeners also
  require a bearer token. Audio is sent to the chosen server.
- An LLM stage requires `--resolver llm` or `--decoder ...`. Local Ollama has no
  provider charge but uses resources. A paid OpenRouter model additionally requires
  explicit model selection, `--allow-cloud`, BYOK and a positive budget. Transcript
  and supplied context then leave the machine.

## What this alpha establishes

Context availability sharply limits identifier restoration. On the completed
**171-clip synthetic holdout / 234 targets**, raw ASR recovered **22/234 (9.40%)**.
Conservative aliases recovered **52/234 (22.22%) with production-collected context**,
versus **129/234 (55.13%) with standin context that supplied the generated requests**.
Production hints recovered 25/234 (10.68%); standin hints recovered 32/234 (13.68%).
The 55.13% result is not a production-context estimate. Restoration helps when
the relevant written form is present; realistic collection and context mismatch
remain alpha limits. Recognized phones added **zero incremental gain in
deterministic fusion** over aliases.
These are formatting gains on synthetic speech, not demonstrated phonemic or
human coding-intent recovery.

The separate matched LLM research comparison has a precision/recall tradeoff.
On the same 171 clips, phone-guided LLM selection recovered **136/234** targets,
with **20 false terms** and **620/1603 word errors**, versus **140/234**, **32**
and **602/1603** without phones. It removed 13 false terms and added one new
false term (net reduction 12), while losing four targets. Deterministic aliases
had 129/234 targets, 18 false terms and 636/1603 word errors. Research used
**5% phone coverage**; the production **50%** gate is unchanged. This does not
establish an overall accuracy win or a new default. See
[matched decoder evidence](docs/results/DECODER_CONTROLS.md).

Restoration also introduced false terms: standin ASR/aliases had **8/18** total
false terms, while production-context scoring had **81/85**. These context
inventories differ, so compare changes within each condition, not their totals.
The completed cached quality and hints reports are under
`D:\contextvoice-data\runs\baselines-real\paired-heldout171-whisper-{quality,hints}\`.

The production collector covered **558/985 target occurrences (56.65%)** in the
full synthetic corpus. Actual joint BPE transport at top64 retained only
**109/985 (11.07%)**, correcting the earlier character-only transport claim.
Hints remain off by default. See [context coverage and transport](docs/results/CONTEXT_ABLATION.md),
[fusion evidence](docs/FUSION.md), and [controls](docs/CONTROLS.md).

Parakeet's completed **400 human clips** (240 LibriSpeech, 160 AMI) had WER
**3.004%** and **8.118%**, respectively, unchanged by conservative aliases.
AMI lexical recall was **198/201 (98.51%)** despite strict TermAcc 0/201 under
uppercase references. That case artifact does not mean no words were recognized;
these selected reading/meeting recordings do not validate human coding dictation.
See [dataset scope](docs/DATASETS.md) and [paired scoring](docs/PAIRED_METRICS.md).

Actual CUDA ASR worked on the development RTX 3060 12 GiB. Budget roughly
**20–50 seconds for cold first use** as a planning allowance, not a bound; CPU,
contention and collection can take longer. The partial product warm HTTP episode
completed **8/12** cached Whisper requests: first use **22.09 s**, then **7** steady
requests with p50/p95 **409/1,285 ms**, excluding explicit context precollection.
Parakeet returned **0/12** before its first-request timeout. Default CUDA lifetime
still releases between clips; warm-mode performance is not a general latency
promise. See [lifecycle](docs/MODEL_RESIDENCY.md) and
[performance scope](docs/results/PERFORMANCE_RELEASE.md) and
[actual partial HTTP evidence](docs/results/WARM_HTTP.md).
Microphone, global hotkey, focus and OS paste still need manual Windows acceptance;
recognized-phone and LLM stages remain experimental.

The lead's completed main integration record includes **1,730 passing offline tests** (three
Windows privilege skips), **35 Node assertions** and **74 final Helium checks**
using synthetic audio and injected engines/clipboard behavior. The audited
**202,489-byte wheel** included all **seven web assets**, before the latest web
fixes; current wheel bytes still need rechecking. See the
[integration record](docs/STATUS.md), [console review](docs/REVIEW_WEB_CONSOLE.md),
[lint evidence](docs/LINT.md) and [wheel audit](docs/RELEASE_AUDIT.md).
Full-tree Ruff still has **12 documented findings**; scoped passing checks do
not establish a clean full-tree lint result.

Configuration defaults are portable after root commit `1136d8f`: source
checkout `.env`, a linked worktree's common main `.env`, or installed-wheel
launch cwd `.env`. An explicit `CONTEXTVOICE_ENV` still takes precedence, and
D: storage defaults are unchanged. The earlier wheel audit's personal-root
limitation describes its historical build; final wheel rechecking remains pending.
See [path selection](src/contextvoice/config_paths.py) and
[runtime wiring](src/contextvoice/config.py).

## Further reading

- [Quickstart and troubleshooting](docs/QUICKSTART.md)
- [Release checklist and evidence requirements](docs/RELEASE_CHECKLIST.md)
- [App, HTTP API and lifecycle contracts](docs/APP.md)
- [Loopback browser boundary](docs/WEB_BRIDGE.md), [warm ASR](docs/MODEL_RESIDENCY.md),
  [GPU-last runtime installation](docs/RUNTIME_INSTALL.md)
- [Browser console behavior and mock/synthetic checks](docs/WEB_CONSOLE.md)
- [Annotated format and downstream system note](docs/RICH_FORMAT.md)
- [Fusion policy](docs/FUSION.md), [context collector](docs/CONTEXT.md),
  [experimental decoder](docs/DECODER.md)
- [Architecture](docs/ARCHITECTURE.md), [sprint plan](docs/PLAN.md),
  [current integration status](docs/STATUS.md)
