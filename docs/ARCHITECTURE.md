# ContextVoice architecture (alpha)

Goal: you speak to a coding agent; the agent receives what you *meant*, including project
identifiers that generic dictation mangles ("use state" -> `useState`, "cloud" -> `Claude`).
Local-first, bring-your-own-key.

```
chat / markdown / repo ──► context collector ──► ContextBundle (weighted Terms)
                                                      │
                ┌─────────────────────────────────────┤
                ▼                                     ▼
audio ──► ASR engine (hints from terms)       terms phonemised (G2P -> IPA)
      └─► phoneme engine (IPA + timings) ───► phonetic matcher
                │                                     │
                └──► fusion / LLM-guided decoder ◄────┘
                                │
                        RichTranscript (spans + alternatives)
                                │
           .plain()  /  .annotated()  ──►  user's model (BYOK)  /  resolver
```

## Package layout (one owner per directory)

| Path | Owner | Contents |
|---|---|---|
| `src/contextvoice/types.py`, `config.py`, `util.py`, `llm.py` | orchestrator | shared contracts, do not edit |
| `src/contextvoice/asr/` | asr | `WhisperEngine`, `ParakeetEngine`; `transcribe(audio, ctx) -> Transcript` |
| `src/contextvoice/phonetics/` | phonetics | `PhonemeEngine.recognize(audio) -> PhoneSeq`, `g2p(text) -> ipa`, `phone_distance(a, b)` |
| `src/contextvoice/context/` | context | `collect(repo=..., markdown=[...], chat=...) -> ContextBundle` |
| `src/contextvoice/fusion/` | fusion | `fuse(transcript, phones, ctx) -> RichTranscript` (phonetic matcher) |
| `src/contextvoice/decoder/` | decoder | experimental LLM-guided decoding (idea 2b) |
| `src/contextvoice/resolve/` | resolver | `resolve(rich, ctx, model) -> str` clean prompt via BYOK LLM |
| `src/contextvoice/eval/` | eval | metrics, runner, report |
| `src/contextvoice/data/` + `scripts/data_*` | data-public, data-synth | dataset builders |
| `src/contextvoice/app/`, `cli.py` | app | pipeline, CLI, HTTP server, push-to-talk client |

## Interfaces

All audio entering an engine is mono float32 16 kHz (`types.as_mono16k`).

```python
class ASREngine(Protocol):
    name: str
    def transcribe(self, audio: np.ndarray, ctx: ContextBundle | None = None) -> Transcript: ...

class PhonemeEngine(Protocol):
    name: str
    def recognize(self, audio: np.ndarray) -> PhoneSeq: ...
```

## Dataset manifest (JSONL, one utterance per line)

Datasets live in `D:\contextvoice-data\datasets\<name>\` with `manifest.jsonl` and
`contexts/<context_id>.json` (a serialised ContextBundle: `{"summary", "snippets", "terms":[{text, spoken_forms, weight, kind, source}]}`).

```json
{"id": "synth-0001", "audio": "audio/synth-0001.wav", "text": "rename useState in AuthProvider.tsx",
 "spoken": "rename use state in auth provider dot t s x", "context_id": "repo-zod",
 "target_terms": ["useState", "AuthProvider.tsx"], "source": "synth-kokoro", "speaker": "af_bella",
 "split": "test"}
```

- `text`: written form, the ground truth we score against.
- `target_terms`: written-form terms in `text` that come from the context; the headline metric.
- `audio` is relative to the dataset dir. 16 kHz mono WAV preferred.

## Metrics (eval)

- **TermAcc**: fraction of `target_terms` appearing exactly (case-sensitive) in the output. Headline.
- **TermFA**: context terms inserted that are not in the reference (false alarms per utterance).
- **WER**: normalised (lower-case, punctuation stripped) word error rate.
- **Latency**: ms per utterance and real-time factor, per stage.

## Rich format

See `RichTranscript.annotated()` in `types.py` and `docs/RICH_FORMAT.md` (resolver owns that doc).
