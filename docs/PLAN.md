# ContextVoice build plan (5-hour alpha sprint)

Start: 2026-10-12 16:40 (local). Hard stop for building: **21:20**. Final report by **21:40**.

## Thesis to test
Context from the user's project (repo identifiers, chat, markdown) plus a phonetic view of the
audio lets small local models transcribe *what the user meant* far better than generic ASR,
measured as **TermAcc** (exact project terms recovered) without hurting WER. Stretch: an
LLM-guided decoder (phonemes + context -> words) beats simple hinting.

## Waves

### Wave 1 (16:45 to ~18:15): build every component in parallel
| Worker | Delivers |
|---|---|
| asr | `asr/`: faster-whisper large-v3-turbo (initial_prompt + hotwords from ctx, word probs, n-best via beam) and Parakeet TDT 0.6B v3 via onnx-asr (timestamps, confidences). Both with and without context. Latency numbers on GPU. |
| phonetics | `phonetics/`: wav2vec2 espeak phoneme recogniser with per-phone timings; G2P via phonemizer + espeakng-loader; phone-feature weighted distance; fuzzy search of a phone span against many terms (fast). Unit tests on synthetic pairs. |
| context | `context/`: collectors for repo (identifiers from code/filenames, camelCase/snake splitting into spoken forms, acronyms "t s x"), markdown, chat export (T3/Claude/plain). Weighting (frequency, recency, rarity vs English wordlist). Caps. |
| data-public | Download + convert to manifest on D: a few public sets: LibriSpeech test-clean subset (sanity WER), an entity/jargon-rich set (e.g. earnings calls, tech talks), any context-biasing benchmark with bias lists (search HF / arXiv, e.g. ContextASR-Bench, HearInContext). Build contexts where the set provides bias lists. `docs/DATASETS.md`. |
| data-synth | Synthetic "spoken coding prompts" set: shallow-clone ~10 popular OSS repos to D:, build their ContextBundle with the context package (or a simple stand-in until it lands), LLM writes realistic dictated requests that use repo terms (written + spoken forms), Kokoro-ONNX TTS across many voices, light augmentation (noise, speed, room). Target 600+ utterances, test/dev split by repo. Cost cap $5. |
| eval | `eval/`: manifest loader, TermAcc/TermFA/WER/latency, runner over any pipeline callable, markdown + JSON reports to `D:\contextvoice-data\runs\eval\` and `docs/results/`. Tiny fixture dataset for tests. |
| resolver | `resolve/` + `docs/RICH_FORMAT.md`: resolver that turns RichTranscript + ctx into a clean prompt via BYOK model (OpenRouter or Ollama); system-note explaining the annotated format to downstream models; test how GPT/Claude/DeepSeek-class models handle the format. Cost cap $2. |
| app | `app/`, `cli.py`: pipeline assembly with pluggable stages (stub what isn't ready), CLI (`contextvoice transcribe file.wav --repo .`), FastAPI server, push-to-talk desktop client (hotkey, record, transcribe, paste into the focused composer, e.g. T3 Code). |
| decoder | `decoder/` research track (idea 2b): (a) n-best + LLM rescoring with context, (b) phoneme-constrained LLM span decoding: uncertain span phones + candidate terms -> choice, (c) logits-level contextual biasing / shallow fusion in Whisper decoding (prefix-trie boosting of term tokens, optional small LM). Write `docs/DECODER.md` with design + first measurements on whatever data exists. Cost cap $4. |

### Wave 2 (~18:15 to ~20:15): integrate and measure
- fusion worker: `fusion/` phonetic matcher (word confidences + phones + term IPA -> spans with candidates).
- baselines/ablation runs on all datasets: plain Whisper, plain Parakeet, + hints, + phonetic fusion, + decoder variants, + resolver.
- decoder round 2 on the real eval sets; keep what wins.
- review workers on merged code (correctness, Windows issues).
- end-to-end test: real wav -> app -> annotated output, latency budget < 1.5 s for a 5 s clip.

### Wave 3 (~20:15 to 21:20): polish what works
- Improve the best pipeline, tune thresholds on dev, report on test.
- README with quick start; `docs/REPORT.md` with results table, what worked, what failed, next steps.
- If the user dropped recordings into `data/my_voice/`, evaluate on them.

## Status
The lead keeps `docs/STATUS.md` current (timestamped, at least every 30 min): active workers,
merged branches, latest numbers, spend, blockers.
