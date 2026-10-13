# Sprint 2 brief (2026-10-13, 16:10 → 22:00)

Build stop **21:30**. `docs/REPORT2.md` and `docs/STATUS.md` final by **21:50**. Push to origin/main.

## Goal
Sprint 1 proved the idea on synthetic audio and built a lot of evaluation. Sprint 2 is about the
**product working for real**. Spend effort on things that improve results and usability, not on
audits, provenance or extra report documents. Keep tests passing, but don't write tests for their
own sake.

North-star metric: **"the agent got what I meant on the first send"**. In practice: TermAcc on
*real human* speech with *live* context, with TermFA close to zero, and end-to-end latency
under 1.5 s warm.

Sprint 1 findings to act on (see `docs/REPORT.md`):
1. Context coverage is the bottleneck. Auto-collected context covered only 140/234 targets and
   TermAcc fell from 136 to 52. Fix context relevance and coverage first.
2. False insertions rise when substitution is eager (FA 8 → 18).
3. No real human coding speech was ever tested. Phonemes had no real mishearings to fix.
4. The LLM stage used outdated models (Sonnet 4.5 failed the schema 0/15; DeepSeek v3.2).
5. Cold start is about 22 s.

## Workstreams (the lead decides staffing, 10–20 parallel Sol workers is fine)
A. **T3 Code live context (top priority).** Make ContextVoice use the *current T3 Code
   conversation* as context: thread messages, the project/worktree path, files touched, terms
   the user and agent used. Investigate how T3 Code stores state locally (under
   `C:\Users\senni\.t3\`, e.g. userdata/SQLite) and/or its MCP/API surfaces. **Read-only access
   only.** Never modify, lock, migrate or write the user's T3 data or installed app. Copy a DB
   to a temp file before opening it if there's any doubt. Deliver a `context/t3.py` collector
   plus a "follow the active T3 thread" mode in the server and desktop client, so the hotkey
   transcribes with the live thread as context and pastes into the T3 composer.
   Stretch: a separate clone of the open-source T3 Code (pingdotgg/t3code) on
   `D:\contextvoice-data\t3code-fork` with a mic button in the composer that calls the local
   ContextVoice server. Build it and launch it as a separate dev instance. Never replace the
   installed app.
B. **Live-context ranking with EmbeddingGemma 2** (text model, local, on D:). Rank candidate terms
   by relevance to the live thread, recent messages, open/recent files and git diff, instead of
   dumping the repo. Measure coverage and TermAcc/FA against the sprint 1 production-context
   numbers.
C. **Real human data from the internet.** Find public, properly transcribed recordings of real
   people talking about code, software and tech. Ideas: tech talk / conference datasets,
   Earnings-22, SPGISpeech subsets, GigaSpeech/YODAS tech segments, Common Voice, VoxPopuli,
   any coding-dictation or developer-speech corpus on HF. Build contexts for them (e.g. from the
   talk's slides/abstract/repo or the surrounding transcript) and a real-speech eval set with
   target terms. Also make the synthetic set harder (several TTS voices, speed, noise, fillers)
   so it produces genuine mishearings. Research-use licenses only; record them in
   `docs/DATASETS.md`; everything on D:.
D. **Training.** If C produces enough data: train something that improves results on the RTX 3060
   12 GB. For example, a LoRA fine-tune of Whisper with context prompts (contextual biasing), or
   a small correction/decision model trained on (heard, candidates, context) → choice. Hold out
   real-speech test data by source or speaker. Report honestly whether it helps.
E. **Calibrated decision step (the "Jev" role).** A step that decides, for each uncertain span,
   whether to substitute a candidate, keep the heard text, or ask the user. It outputs a
   calibrated probability with abstention. TypeSafe AI's Jev would be the natural engine, but we
   have no key, so put it behind an interface (`decide(span, candidates, ctx) -> choice, p`) with
   backends: a trained small classifier (from D), an LLM, and a stub for Jev. Tune it to push
   TermFA toward 0.
F. **Newer models.** Re-run the LLM resolver/decoder with current models via OpenRouter, e.g. a
   current Claude Haiku/Sonnet 5.x, a GPT-6 fast tier, a current DeepSeek or Gemini flash. Fix
   schema handling (use structured outputs/JSON mode correctly). You may update the pricing
   table in `llm.py` so current models are allowed. Keep the spend guard.
G. **Cloud transcription backend.** Add an optional cloud ASR engine and use it as the
   bar to beat. Gemini audio models via OpenRouter accept audio plus a text prompt, so the
   context can go in the prompt. Add OpenAI GPT-Transcribe (prompt + keywords) behind
   `OPENAI_API_KEY`, which is currently empty: implement it and skip it if the key is missing.
   Compare local vs cloud on the real-speech set.
H. **Latency and UX.** Keep the model warm (background service), prepare context incrementally,
   and kill the cold start. In the desktop/console flow, show uncertain spans to the user
   ("cloud → Claude?") with one-key accept instead of guessing silently.

## Budgets and constraints
- OpenRouter: the ledger total is capped at `OPENROUTER_BUDGET_USD=20`. Sprint 1 spent about
  $2.26, which leaves about $17.7. Sprint 2 target: **at most $15**. Track with
  `contextvoice.llm.spent_usd()`.
- GPU: one RTX 3060 12 GB. Use `gpu_lock()`. Training jobs get priority windows and must
  checkpoint.
- Storage: all models/datasets/checkpoints under `D:\contextvoice-data\`. Total new data under
  ~80 GB.
- Secrets: only in `C:\Users\senni\contextvoice\.env`. Never print, log or commit them.
- Team rules from `docs/TEAM.md` still apply (worktrees, branches, shared venv). Clean up stale
  sprint 1 worktrees if they get in the way (`git worktree prune`; keep the branches).
- The Claude orchestrator has scarce usage. Run fully autonomously and never wait on it. If it
  goes silent, keep going and finish the report on time.

## Final report (`docs/REPORT2.md`, short: aim for under 250 lines)
1. What a user can do now (exact commands, including the T3 live-context flow).
2. Results table: real-speech set and synthetic holdout. Columns: local vs cloud, production
   context vs live/ranked context, decision step on/off, old vs new LLMs, trained model on/off.
   Rows: TermAcc, TermFA, WER, latency.
3. What worked, what didn't, and the next 3 steps.
