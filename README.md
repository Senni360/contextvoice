# ContextVoice (alpha)

Local-first dictation for coding agents. ContextVoice transcribes speech, then uses
your project's identifiers (file names, symbols, notes, chat) to restore terms that
speech recognition mangles: `use state` becomes `useState` when your repo has it.

Three ways to use it:

- **`transcribe`**: a recording in, text out.
- **`serve`**: a local HTTP API plus a browser console at `/console/`.
- **`desktop`**: hold a hotkey, speak, and the text prints or pastes into the focused window.

Everything runs locally by default. No API key is needed. Cloud models are opt-in
behind `--allow-cloud` and a spend cap.

## Requirements

- Python **3.12** (3.13 is not supported yet).
- [uv](https://docs.astral.sh/uv/) (recommended) or pip.
- About **6 GB** of disk for dependencies (PyTorch is most of it), plus about 2 GB per ASR model.
- Optional: an NVIDIA GPU with a recent driver. CPU works but Whisper large-v3-turbo is slow on it.

| Platform | `transcribe` / `serve` | `desktop` hotkey | `desktop --paste` |
|---|---|---|---|
| Windows x64 | yes (CUDA or CPU) | yes | yes |
| Linux x64 | yes (CUDA or CPU) | X11 only, untested | no (Windows-only clipboard code) |
| macOS | CPU only, untested | needs Accessibility permission, untested | no |

## Install

```bash
git clone https://github.com/Senni360/contextvoice.git
cd contextvoice
uv sync                    # creates .venv with the locked dependencies
uv run contextvoice --help
uv run contextvoice doctor --metadata-only   # inventory only, no model load
```

With pip: `python -m venv .venv`, activate it, then `pip install -e .`. pip installs
PyTorch from PyPI, so on Windows that is the CPU build. For CUDA, install torch from
`https://download.pytorch.org/whl/cu128` first.

## First transcription

```bash
uv run contextvoice transcribe path/to/recording.wav --repo path/to/your/project --output annotated
```

The first run downloads the Whisper large-v3-turbo model (about 1.6 GB) into the data
directory, then loads it, which can take tens of seconds. Use `--device cpu` or
`--device cuda` to choose explicitly. `--asr parakeet` selects the Parakeet engine.

`--output annotated` keeps unresolved alternatives visible, for example
`rename [[heard "use state" | use state 0.91 | useState 0.40]]`, so the agent receiving
the text can resolve them. Scores are heuristics, not probabilities. The other formats
are `plain` (the default), `json`, `raw`, `corrected` and `agent`.

Context sources (all optional, combinable):

- `--repo PATH`: identifiers from a code repository.
- `--markdown FILE`: a notes file (repeatable).
- `--chat FILE`: a chat export.

## Browser console

```bash
uv run contextvoice serve --port 8000
```

Open <http://localhost:8000/console/>, record or upload audio, and enter a repository
path (resolved on the server's machine). The server listens on loopback only. Exposing
it with `--allow-remote` requires a bearer token in `CONTEXTVOICE_API_TOKEN`. Add
`--warm-model` to keep the model loaded between requests.

## Hold-to-talk

```bash
uv run contextvoice desktop --repo path/to/your/project --output annotated
```

Hold **Ctrl+Alt+Space**, speak, and release. Output prints in the terminal. Add `--paste`
(Windows only) to replace the clipboard and press Ctrl+V in the window that had focus.
It never presses Enter. `--hotkey` and `--input-device` change the chord and microphone.

## Configuration

Settings come from the process environment or a `.env` file in the checkout root; see
[`.env.example`](.env.example). None are required.

| Variable | Purpose |
|---|---|
| `CONTEXTVOICE_DATA` | Models, caches and outputs. Defaults to `%LOCALAPPDATA%\contextvoice`, `~/Library/Application Support/contextvoice` or `~/.local/share/contextvoice`. |
| `CONTEXTVOICE_ENV` | Path of an alternative `.env` file. |
| `CONTEXTVOICE_API_TOKEN` | Bearer token for remote `serve` and `desktop --server-url`. |
| `OPENROUTER_API_KEY`, `OPENROUTER_BUDGET_USD` | Only for opt-in cloud ASR and LLM stages. |

ContextVoice points `HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME` and `NUMBA_CACHE_DIR` into
the data directory unless you have already set them, so model downloads stay in one
place. `uv run contextvoice doctor` shows the resolved paths.

## Defaults and safety

- Local Whisper ASR, conservative fusion, plain output. No LLM, decoder or phoneme stage.
- `--asr-hints` biases recognition toward project terms. It is off by default because it
  can insert identifiers that were never spoken.
- Any cloud stage (`--resolver llm`, `--decoder ...`, OpenRouter ASR) needs
  `--allow-cloud`, an explicit model, `OPENROUTER_API_KEY` and a positive budget. The
  transcript and context then leave your machine. Local Ollama models (`ollama/...`)
  stay on-device.
- Context collection skips likely secrets heuristically. Review it before any cloud use.

## Optional integrations

- **T3 Code**: `--follow-t3` / `--t3-thread ID` read recent chat context from a local
  T3 Code install (`~/.t3`), read-only. Ignore it if you don't use T3 Code.
- **Ollama**: `--resolver llm --model ollama/qwen2.5:3b` runs a local correction model.

## Development

```bash
uv sync --group dev
uv run pytest -m "not gpu and not network"
```

`gpu` and `network` tests need downloaded models or internet access. `scripts/` and
most of `docs/` are research tooling and lab notes from the alpha's evaluation;
results are summarized in [docs/ALPHA_EVIDENCE.md](docs/ALPHA_EVIDENCE.md) and
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the pipeline.

## Status

Alpha. On synthetic coding dictation, conservative restoration roughly doubled exact
identifier recovery over raw ASR, but only when the right context was supplied, and
it can introduce wrong terms. It has not been validated on real users' coding
dictation. See [docs/ALPHA_EVIDENCE.md](docs/ALPHA_EVIDENCE.md).
