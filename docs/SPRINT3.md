# Sprint 3 brief (2026-10-14, 18:30 → 23:20)

Build stop **23:00**. `docs/REPORT3.md` and `docs/STATUS.md` final by **23:20**. Push to origin/main.

## Goal
Sprint 2 showed that an LLM rewrite of the raw transcript (Sol) recovers 225/237 terms on real
lectures. On the user's private T3 messages it gets 55/85, but adds 12 genuinely wrong changes,
and it is slow (3–5 s). The local pipeline is safe, but in 72 of the 86 Gemini-only recoveries it
never generated the right candidate at all. Sprint 3 makes it **accurate, safe and fast on the user's real
voice**.

**The user's priorities: only speed and accuracy matter.** Cost is not a concern as long as
one request stays well under ~10k tokens. Cloud models are fine, including any ASR or LLM
provider. A local model is *not* required.

North star: "the agent got what I meant on the first send". Concrete targets on the user's
own recordings:
- TermAcc up.
- Genuine wrong changes close to 0.
- **Stop → editable text ≤ 1.5 s p50**, measured end to end.

## Workstreams (the lead decides staffing; 10–20 parallel Sol workers is fine)

### R. Real data from the user's own dictation apps (do this first; everything else evaluates on it)
- **Sources.** The user has been dictating for weeks with three apps. **Read-only:** copy the files
  to `D:\contextvoice-data\user-dictation\` before opening them. Never modify the app folders, and
  don't stop or interfere with the running apps.
  - **Handy:** `%APPDATA%\com.pais.handy\recordings\` holds 685 audio files (~580 MB).
    `history.db` (SQLite) holds the transcripts.
  - **Spokenly:** `%APPDATA%\Spokenly\History\<date>\` holds 32 audio files plus whatever
    metadata sits next to them.
  - **Wispr Flow:** `%APPDATA%\Wispr Flow\flow.sqlite` (196 MB). Inspect it for transcripts and
    any audio blobs. It may store only text.
- **Labels.**
  - **Gold:** only the user's answers in the review pack or explicit review-panel
    accept/reject actions. Gold scoring runs after the user fills the pack.
  - **Silver:** multi-engine agreement, with the original app transcript as a baseline.
    Document engines, agreement policy and label provenance for every eval item.
  - **T3 context only:** timestamp joins recover the strictly preceding T3 messages as live
    context. Sent messages are mostly unchecked app output and are **not near-gold labels**.
    Never use the current/future sent message as correction context or a reference.
- **Language.** Detect language per clip (English vs Dutch/mixed, with uncertain cases
  explicit). Score these groups separately. English-forced errors on Dutch/mixed clips do not
  count as term misses; test auto-detection/code-switching support.
- **Handy baselines.** Keep `transcription_text` and `post_processed_text` separately. Report
  both Handy raw and Handy post-processed, the latter representing the user's current workflow.
- **Context coverage.** Handy recordings span 2026-08-19 through 2026-10-01. Report overlap
  with copied T3 history and counts with/without strictly prior live thread context. Match by
  recording timestamp; no-context clips remain in ASR U, only context-bearing clips evaluate
  contextual S/T/W. Do not substitute future thread context.
- **Splits.** Build a dev split and a frozen test split, split by date. Include genuine negative
  controls: dictations with no technical term.
- **User review pack.** Select about 40 clips independently of silver agreement: prioritize disagreement, term
  density and changed outputs, and include about five easy/negative controls. Build a local HTML page at
  `D:\contextvoice-data\user-review\index.html`. For each clip it shows:
  - An audio player.
  - The original app transcript.
  - Our best outputs.
  - A blank "what I actually said" field, saved to a local JSON.

  The user will fill it in after the sprint. Leave a one-command script that re-scores
  every saved engine/path output against the completed review JSON. **Do not commit the user's audio or private
  transcripts to git.** Commit only aggregate metrics and scripts.
- **Privacy.** The user has authorized sending these recordings and transcripts to the cloud ASR
  and LLM providers used in this sprint. Use no other third parties.

### S. Generate, then verify (fast win, do it early)
- Treat every edit from the generative resolver as a *proposal*. Gate each proposed span with:
  - A phonetic/sound-alike distance between the heard span and the proposed span (G2P or
    phoneme edit distance). This needs no audio.
  - The existing teacher-forced acoustic verifier (`--acoustic-verify`).
  - A case change is safe only when the heard token is already a known identifier or term
    in the strictly prior context and a lexicon term matches it. Case alone is not evidence:
    "rust on the bike" → "Rust" and "react to the error" → "React" are genuine wrong edits.
    Other unsupported format/new-token proposals are flagged rather than inserted.
- Score the gate in strict mode on `data/controls/dictation_controls.jsonl` (632 public
  false-insertion controls, including Dutch/mixed). Preserve case/identifier distinctions;
  report trap false insertions and positive retention separately. Re-score the saved
  private61 outputs after changing this rule, without new calls or private threshold tuning.
- First, re-score the saved sprint 2 private61 Sol/Flash outputs offline, without new calls.
  Goal: keep ≥50/55 hits and cut genuine wrong changes from 12 to ≤2.
- Then run it on the user's real recordings from R. If it holds up, make it the default path.

### T. Fix candidate generation (the main local bottleneck)
- **Project lexicon.** Pull identifiers from the active repo/worktree: symbols (tree-sitter or
  regex), package/dependency names, file names, terms from the T3 thread, and git log.
- **Spoken forms.** Generate spoken forms for each entry (`useState` → "use state",
  `JSONParser` → "jason parser", acronyms spelled out). Then index the lexicon by phonetic keys,
  so a heard span finds its nearest lexicon terms.
- **Bias the ASR itself, not just the prompt.** Every cloud engine with a keyword/phrase feature
  gets the ranked top-N lexicon as its boost list (see U):
  - ElevenLabs Scribe keyterms.
  - Deepgram keyterm prompting.
  - Azure phrase lists.
  - AssemblyAI keyterms.
  - The OpenAI transcribe prompt.

  Also try trie/logit biasing for local Whisper, or NeMo Parakeet word boosting, if it is cheap.

### U. Cloud ASR bake-off: speed and accuracy (OpenRouter only)
Compare every reachable audio/transcription-capable model on **OpenRouter** on the user's
silver-labelled dev split, with and without context/keyterms:
- **Discovery.** Query the OpenRouter models API; inspect audio input modalities and
  transcription support. Include ElevenLabs Scribe, Microsoft transcribe, OpenAI transcribe,
  Gemini, and any other reachable audio models. Report absent/unreachable models honestly.
- **Transport.** Every cloud ASR request goes through OpenRouter using the existing key and
  shared spend guard. No direct-provider API calls or key-dependent adapters; no direct-provider
  keys will be added. Pass ranked keyterms/context through each model's supported OpenRouter
  interface, and record when that feature is unsupported.
- **Measure** silver TermAcc, disagreement/new changes and WER, with genuine wrong changes
  reserved for user-gold review. Keep the source engines and scoring exclusions explicit to
  avoid treating agreement with a label-generating engine as independent accuracy. Use
  leave-one-engine-family-out consensus or fixed label engines never scored. Gold rescoring
  must report silver-to-gold agreement after the user completes the review pack.
- **Latency.** Batch: upload → text. Streaming, when the OpenRouter interface supports it:
  last audio chunk → final text. Report unsupported streaming rather than implying batch is
  realtime. Measure per-clip wall clock from Stop/upload start through encoding, upload, HTTP
  and returned text (p50/p95), with at most three concurrent clips. Report composer delivery
  separately when measured.

### V. Latency: correct while the user speaks
- Stream audio to an OpenRouter streaming ASR if supported (or chunked local Whisper) while recording.
- Run the correction incrementally on stable chunks, so at Stop only the tail remains.
- Cache the stable context prefix (OpenRouter/provider prompt caching) and keep connections warm.
- Try fast LLMs for the correction step: Gemini flash/lite, GPT fast tiers, Haiku 5.5, Groq or
  Cerebras-hosted models via OpenRouter.
- Report end-to-end Stop → editable text p50/p95 on real recordings.

### W. Let the agent resolve ambiguity (the user specifically wants this)
- Add an output mode that keeps confident text plain and marks uncertain spans inline for the
  coding agent, e.g. `rename you State [maybe: useState] in AuthProvider`. Find a compact,
  unambiguous format. Add a short instruction an agent understands; T3 can include it once per
  thread or inline.
- **Evaluate intent, not transcript.** Give a coding LLM (e.g. Sol or Sonnet via OpenRouter) the
  live T3 context plus each variant: raw, auto-corrected, annotated. Ask it to state the intended
  instruction or identifiers. Score against silver reference labels now and user review-pack gold after it is filled.
  Sent T3 messages are not intent gold; report this limitation explicitly. This is the closest proxy
  for the north star. Report which output mode wins.
- Wire the winning mode into the server, the desktop client and the T3 mic fork as a selectable
  option.

### X. Learning loop from explicit user review
- Collect **only explicit review-panel accept/reject actions and future review-pack answers**.
  Do not learn corrections from T3 sent-message/edit diffs; those messages are usually unchecked.
- Build a personal correction memory: heard form → user-confirmed intended term, with counts
  and applicable context. Feed it into the lexicon (T) and verifier (S).
- Implement ingestion now; populated learning and gold accuracy are deferred until the user
  reviews clips. Measure on an earlier-review/later-review time split when labels exist.
- Include the memory ingestion and saved-output rescoring in the one-command review workflow.

### Y. Jev (TypeSafe) decision backend
`TYPESAFE_KEY` is now set in `.env`. Try Jev as a backend of the existing
`decide(span, candidates, ctx)` interface, for the keep/substitute/ask decision on proposals from
S. Compare its calibration and FA with the S gate. If the API is unclear or unreachable, record
that and move on within 30 minutes.

## Budgets and constraints
- **OpenRouter.** The ledger currently stands at about $6.95. Raise `OPENROUTER_BUDGET_USD` in
  `.env` to **50** (change only that value). Sprint 3 target: ≤ $35 total across all providers.
- **ASR transport.** OpenRouter only. Track all cloud ASR and LLM spend in the shared ledger;
  TypeSafe/Jev is the separately authorized decision-backend experiment, not an ASR provider.
- **Per-request size.** Keep every request well under 10k tokens.
- **GPU.** Use `gpu_lock()`.
- **Storage.** Big files go under `D:\contextvoice-data\`.
- **Secrets.** Secrets stay only in `.env`. Never print, log or commit them.
- **T3 data and installed apps (T3, Handy, Spokenly, Wispr Flow).** Read-only; work only on
  copies.
- **Team rules.** The `docs/TEAM.md` rules apply. Prefer product progress over audits; keep the
  tests passing.
- **The Claude orchestrator has scarce usage.** Run fully autonomously, never wait on it, and
  finish on time even if it goes silent.

## Final report (`docs/REPORT3.md`, under 250 lines)
1. What the user can do now: exact commands, including the new default path and the output
   modes.
2. Results on the **user's own recordings**, date-held-out test split, explicitly **silver labels**.
   User-gold scoring is pending the completed ~40-clip review pack; include the one-command
   rescore invocation. Sent T3 messages must not serve as labels. Columns:
   engine/path. Rows:
   - TermAcc.
   - Silver disagreements/new changes; genuine wrong changes only when user gold exists.
   - WER.
   - Agent-intent accuracy.
   - Stop → text p50/p95.
3. The review pack location and how to fill it in.
4. What worked, what didn't, and the next 3 steps.
