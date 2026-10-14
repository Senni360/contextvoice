# M: app-dictation vocab extraction (sprint 3)

Script `scripts/extract_app_vocab.py` reads private config copies on D: only
(never %APPDATA%) and writes `sprint3-c/appdicts/user_app_lexicon.json`
(`{term, replacement?, source_app, kind}`) plus redacted
`app_settings_summary.json`. Counts below, never contents.

## Wispr Flow (`%APPDATA%\Wispr Flow\`)
- Settings: `config.json` (prefs.user…, context, cache). No secrets in it.
- Personal dictionary: `flow.sqlite` table `Dictionary`
  (phrase, replacement, manualEntry, isSnippet, isStarred, source).
  **0 rows locally** (live snapshot too); `Shared Dictionary\db` also 0 rows.
  Dictionary/history live server-side (`cloudSync=true`).
- Style config (present, usable as format hints): `personalizationStyles`
  (5 slots), `userVoices` (4 slots), `polishInstructions`, `shouldAutoLearnWords=true`,
  `defaultTranscriptionFormat="Apply AI formatting"`, langs used en/nl/engb.
- History schema: `History(asrText, formattedText, editedText, audio BLOB,
  builtInAudio BLOB, opusChunks JSON, desiredAsr/Formatted, …)` — raw vs
  formatted text stages exist, **but 0 local rows, so no local audio blobs**.
- Polish log (17 rows): providers cerebras/gpt-oss-120b, openai/gpt-5-nano;
  engine for live dictation is Wispr server-side (not locally visible).

## Handy (`%APPDATA%\com.pais.handy\`)
- `settings_store.json`: **15 custom words**, no custom filler words.
- ASR: local whisper-large-v3 (Q5_K_M gguf), language auto, no translate.
- Post-process: enabled, provider Anthropic, model claude-haiku-4-5-20251001,
  2 prompts (934 / 3198 chars, latter selected); history.db holds 4 distinct
  prompt variants over 676 rows. `word_correction_threshold=0.18`.
- `history.db`: `transcription_history(id, file_name, timestamp, saved, title,
  transcription_text, post_processed_text, post_process_prompt,
  post_process_requested)` — raw and post-processed kept separately (9 null
  post-processed). 685 wavs alongside.

## Spokenly (`%APPDATA%\Spokenly`, `%LOCALAPPDATA%\app.spokenly.windows\`)
- `settings.json`: **no custom-vocabulary store** (zero vocab/glossary/keyword
  hits). 2 modes; `coding` mode has a 3426-char prompt, temp 0, minimal effort.
- Engines (OpenRouter BYOK): ASR `microsoft/mai-transcribe-2`,
  LLM `openai/gpt-oss-120b:nitro` (one provider failing, one tested).
- History: `History/<date>/<uuid>.json` + sibling `.wav` (33 clips):
  `{id, creation_date, content.dictation.success{transcription_text,
  ai_result_text, mode_id, model_id, audio_file_name, audio_duration,
  paste_destination{…}}}` — raw + AI result + target-app metadata per clip.

## For R and T
- R: use Handy's raw vs post-processed columns as baseline pair; Spokenly's
  transcription/ai_result likewise. Wispr contributes no local audio or labels.
- T: seed the project lexicon with the 15 Handy custom words (private, D: only);
  they are the user's own highest-value spoken-form targets. Wispr's
  `shouldAutoLearnWords` + style slots suggest a learning loop like X is viable.
- Privacy: raw config copies stay on D:; this doc and the script carry no terms,
  prompts, or keys.
