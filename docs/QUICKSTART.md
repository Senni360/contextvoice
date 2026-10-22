# Use ContextVoice day to day

ContextVoice takes what you say and puts it in the app you are using. It can
peek at your project and a recent T3 thread so names are spelled more like the
code. You do not need to know how the models work.

Run the commands below from this checkout. The launcher is `scripts\cv.ps1`.
Install repair, if you ever need it, stays in [RUNTIME.md](RUNTIME.md) and
[RUNTIME_INSTALL.md](RUNTIME_INSTALL.md). Mic details are in [T3_MIC.md](T3_MIC.md).

## One-time check

Python is `D:\contextvoice-data\venv\Scripts\python.exe`. Models stay on D:.
The app reads `OPENROUTER_API_KEY` from `C:\Users\senni\contextvoice\.env`
(this worktree uses that same file). Never print, paste, or commit it.
Check that the name is set without showing the value:

```powershell
$hit = Select-String -LiteralPath 'C:\Users\senni\contextvoice\.env' -Pattern '(?m)^OPENROUTER_API_KEY=\S+'
if ($hit) { 'OPENROUTER_API_KEY is set' } else { 'OPENROUTER_API_KEY is missing' }
```

Then, from this folder, inventory the machine without loading a model:

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:PYTHONDONTWRITEBYTECODE = '1'
& D:\contextvoice-data\venv\Scripts\python.exe -m contextvoice.cli doctor --metadata-only
```

Doctor does not read `.env`, so a key that lives only there can look `MISSING`
and still work when the app starts. Whisper files should be under
`D:\contextvoice-data\models\whisper\large-v3-turbo`. A clean doctor run means
the inventory finished, not that the microphone is already working.

## Path A: warm server, then the hotkey in normal T3

Leave the normal T3 app open. In one window:

```powershell
.\scripts\cv.ps1 start
```

That starts `contextvoice serve` on `127.0.0.1:8765` with `--warm-model`,
`--warmup`, and `--follow-t3`. The first start loads the speech model and can
take a little while. On CUDA the server holds the shared GPU until you stop
it. Context is a recent T3 thread, not whichever box is focused.

Focus the T3 composer, then in a second window:

```powershell
.\scripts\cv.ps1 desktop
```

Hold **Ctrl+Alt+Space**, speak, and release. That desktop command uses
`--server-url http://127.0.0.1:8765`, `--follow-t3`, and `--paste`. Paste
goes into the window that had focus, with Ctrl+V, and does not press Enter.
It replaces the clipboard.

The review console for this server is <http://127.0.0.1:8765/console/>
(keep the slash).

## Path B: the T3 mic fork

This is a separate development copy of T3, not the installed app. Its files
stay under `D:\contextvoice-data\t3-mic-runtime`. Stop path A first; the two
servers cannot share port 8765.

```powershell
.\scripts\cv.ps1 stop
.\scripts\cv.ps1 mic-fork
```

`mic-fork` runs `scripts\t3_mic.ps1 -Action Server`, then `-Action Dev`.
The default server is Whisper on `--device cuda` with `--asr-hints`,
`--fusion code-suggestions`, `--warm-model`, `--warmup`, `--acoustic-verify`,
`--asr-language auto`, and `--proposal-gate none`. `-OutputMode` is passed
through as `--output-mode`. Open the pairing URL the dev runner prints. Click
the mic, speak, click Stop, and edit the text it inserted. It does not send
the message. Allow the microphone in Helium. The first dev startup can take
several minutes.

## Output modes

| You want | What to pass |
| --- | --- |
| Plain text, the default | `--output plain` or `--output-mode plain` |
| The corrected line | `--output corrected` or `--output-mode corrected` |
| Doubts left visible | `--output annotated`, or agent mode below |

Annotated text looks like `[[heard "use state" | useState 0.91 | use state 0.40]]`.
Those numbers are hints, not probabilities. Agent mode is the `[maybe: ...]`
form the product actually writes:

```text
rename [[cv:{"heard":"you State","maybe":["useState"]}]] in AuthProvider
```

The heard words stay. `maybe` is a suggestion the program did not apply. Use
plain when you trust the line, corrected when you want the rewrite, and
annotated or agent when a coding agent should see the doubt. `start` and
`mic-fork` take `-OutputMode`; `desktop` takes `-Output`. Annotated is a
desktop `--output` value. Server `--output-mode` is `plain`, `raw`,
`corrected`, or `agent`.

## Speed versus accuracy

**Placeholder, to be replaced from [REPORT3.md](REPORT3.md).** The 14 October
2026 draft has no winning mode, and the final default is still open.

Flags aimed at a faster stop, not a measured winner: `--warm-model`,
`--warmup`, `--incremental-asr` on both `serve` and `desktop --server-url`,
and `--resolver incremental` (OpenRouter corrects the stable tail; also pass
`--allow-cloud`). `--asr cloud-chunks` is the overlapping OpenRouter batch
path and needs `--allow-cloud` plus `--asr-model`.

Flags aimed at a more careful line, not a measured winner: `--output-mode
corrected` or `agent`, `--proposal-gate phonetic` or `--proposal-gate
acoustic` (a rejected edit keeps what was heard), `--resolver generative`
with `--allow-cloud`, and `--asr-hints`. `--acoustic-verify` is experimental
and can invent terms. Anything with `--allow-cloud` sends audio or context
off this PC. Cloud audio also uses `--asr-spend-tag` (default `app-asr`) and
`--asr-budget-usd` (default 2, and no higher than 2).

## Reviewing and teaching it

`.\scripts\cv.ps1 review` serves the listening pack at
<http://127.0.0.1:8773/>. The page is
`D:\contextvoice-data\user-review\index.html`; opening that file by itself
does not save. Listen, type what you actually said, and save. Accept or
reject a variant only when you mean it. That explicit choice is what later
memory is allowed to learn.

## If something is wrong

- **No mic.** Allow the microphone for the terminal, or for Helium on path B.
  Choose a device with `desktop --input-device` (a name or an index).
- **Server down.** <http://127.0.0.1:8765/health> should answer. If it does
  not, run `.\scripts\cv.ps1 start`. `stop` only stops processes this
  launcher started. If some other program is on 8765, stop that one yourself.
- **Slow first run.** Warmup loads the model before the first clip. Later
  clips reuse it until you stop the server. A cold load often takes half a
  minute, sometimes longer.
- **Wrong words.** Try `-Output annotated` or `-Output agent` so the doubtful
  span stays on screen. `--follow-t3` follows a recent thread, not the
  focused box. `--asr-hints` can insert names you never said. Teach a miss
  in the review pack.

`.\scripts\cv.ps1 stop` stops the warm server, the mic server, and a
background review. Ctrl+C stops the window in front of you.
