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
  - **Near-gold:** join each dictation (by timestamp) to the T3 message the user actually sent
    shortly afterwards. Use the read-only T3 reader from sprint 2. The sent text, often edited by
    hand, is the closest thing to gold. The T3 thread state at that moment is the *real* live
    context.
  - **Silver:** the original app transcript, and agreement across ASR engines. Document which
    label each eval item uses.
- **Splits.** Build a dev split and a frozen test split, split by date. Include genuine negative
  controls: dictations with no technical term.
- **User review pack.** Select about 25 clips: hard cases, clips where engines disagree, and clips
  where our system changed something. Build a local HTML page at
  `D:\contextvoice-data\user-review\index.html`. For each clip it shows:
  - An audio player.
  - The original app transcript.
  - Our best outputs.
  - A blank "what I actually said" field, saved to a local JSON.

  The user will fill it in after the sprint. **Do not commit the user's audio or private
  transcripts to git.** Commit only aggregate metrics and scripts.
- **Privacy.** The user has authorized sending these recordings and transcripts to the cloud ASR
  and LLM providers used in this sprint. Use no other third parties.

### S. Generate, then verify (fast win, do it early)
- Treat every edit from the generative resolver as a *proposal*. Gate each proposed span with:
  - A phonetic/sound-alike distance between the heard span and the proposed span (G2P or
    phoneme edit distance). This needs no audio.
  - The existing teacher-forced acoustic verifier (`--acoustic-verify`).
  - A rule that case/format-only edits are safe, while new or unknown tokens with low support
    are flagged rather than inserted.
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

### U. Cloud ASR bake-off: speed and accuracy
Compare every engine we can reach on the user's dev split, with and without context/keyterms:
- **Engines.** ElevenLabs Scribe (batch + realtime), Microsoft (Azure AI Speech / MAI
  transcribe), Deepgram Nova, AssemblyAI, OpenAI gpt-transcribe, and Gemini audio via
  OpenRouter. Also any OpenRouter audio-capable model.
- **Keys.** Keys live in `.env`. Implement each engine behind a common interface and **skip
  cleanly if its key is missing**. Expected names: `ELEVENLABS_API_KEY`,
  `AZURE_SPEECH_KEY`/`AZURE_SPEECH_REGION`, `DEEPGRAM_API_KEY`, `ASSEMBLYAI_API_KEY`,
  `OPENAI_API_KEY`. The user may add keys during the sprint, so re-check `.env` periodically.
  Never print key values.
- **Measure** TermAcc, genuine wrong changes, WER and **latency**:
  - Batch: upload → text.
  - Streaming: last audio chunk → final text.

### V. Latency: correct while the user speaks
- Stream audio to a streaming ASR (or chunked local Whisper) while recording.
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
  instruction or identifiers. Score against the near-gold sent message. This is the closest proxy
  for the north star. Report which output mode wins.
- Wire the winning mode into the server, the desktop client and the T3 mic fork as a selectable
  option.

### X. Learning loop from what the user actually sends
- Collect a diff from these sources:
  - What ContextVoice or the app produced vs what the user actually sent (from the T3 DB).
  - Accept/reject actions in the review panel.
- Build a **personal correction memory** from the diffs: a heard form → intended term, with
  counts and the context it applies to. Feed it into the lexicon (T) and the verifier (S).
- Measure on a time-split: learn from earlier dictations and test on later ones.

### Y. Jev (TypeSafe) decision backend
`TYPESAFE_KEY` is now set in `.env`. Try Jev as a backend of the existing
`decide(span, candidates, ctx)` interface, for the keep/substitute/ask decision on proposals from
S. Compare its calibration and FA with the S gate. If the API is unclear or unreachable, record
that and move on within 30 minutes.

## Budgets and constraints
- **OpenRouter.** The ledger currently stands at about $6.95. Raise `OPENROUTER_BUDGET_USD` in
  `.env` to **50** (change only that value). Sprint 3 target: ≤ $35 total across all providers.
- **Other providers.** Track direct-provider spend (ElevenLabs/Azure/etc.) in the same ledger or
  a sibling one.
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
2. Results on the **user's own recordings**, test split, near-gold labels. Columns:
   engine/path. Rows:
   - TermAcc.
   - Genuine wrong changes.
   - WER.
   - Agent-intent accuracy.
   - Stop → text p50/p95.
3. The review pack location and how to fill it in.
4. What worked, what didn't, and the next 3 steps.
