# Sprint-4 research: fast, safe contextual dictation (memo M)

Goal: Stop→text ≤1.5 s p50, high TermAcc on tech terms, ~0 wrong insertions.
User: Dutch native, dictates EN, sometimes NL/mixed. Cost irrelevant; any OpenRouter cloud model OK.
Sprint-2/3 baseline: Sol rewrite 225/237 public but 55/85 + 12 genuine wrong on private T3, 3–5 s;
local pipeline safe but misses candidates in 72/86 Gemini-only wins. Companion catalogue:
[OpenRouter ASR models](m-openrouter-asr.md). Sprint brief: [SPRINT3](../SPRINT3.md).

## 1. State of the art (2025–2026)

### 1.1 Contextual biasing for ASR

- **Cloud keyterm APIs (first choice for sprint 4).** Deepgram Nova-3 `keyterm`
  (≤100 terms, mid-stream updates): https://developers.deepgram.com/docs/keyterm ;
  OpenAI gpt-transcribe `keywords[]` + `prompt`:
  https://platform.openai.com/docs/guides/speech-to-text ;
  Azure phrase lists (runtime, weighted, realtime-only):
  https://learn.microsoft.com/en-us/azure/ai-services/speech-service/improve-accuracy-phrase-list ;
  Gemini 3.5 Transcribe `custom_vocabulary` (≤1000 phrases):
  https://ai.google.dev/gemini-api/docs/transcribe ;
  Mistral Voxtral batch context biasing (≤100 terms): https://docs.mistral.ai/capabilities/audio/ ;
  AssemblyAI `word_boost` + `boost_param`: https://www.assemblyai.com/docs/ ;
  ElevenLabs Scribe keyterms/prompt cookbook:
  https://elevenlabs.io/docs/eleven-api/guides/cookbooks/speech-to-text ;
  Google STT speech adaptation baseline:
  https://cloud.google.com/speech-to-text/docs/adaptation-model
- **Trie / shallow-fusion / logit biasing (local path).** TCPGen tree-constrained
  pointer generator (the core idea): https://arxiv.org/abs/2007.09704 ;
  NeMo context biasing for CTC/Transducer beam search: https://github.com/NVIDIA-NeMo/Speech ;
  faster-whisper `hotwords` decode param (cheapest local biasing):
  https://github.com/SYSTRAN/faster-whisper ;
  whisper.cpp prompt/grammar constrained decoding: https://github.com/ggerganov/whisper.cpp ;
  base Whisper prompt conditioning: https://github.com/openai/whisper ;
  Parakeet-TDT-0.6B-v3 checkpoint: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- **CTC word spotting (candidate generation, matches our S/T gap).** wav2vec2 CTC
  forced alignment → per-word spans/confidence:
  https://pytorch.org/audio/stable/tutorials/forced_alignment_tutorial.html ;
  SpeechBrain CTC + LM shallow fusion recipes: https://github.com/speechbrain/speechbrain ;
  fairseq wav2vec2 lexicon beam search with tunable `word_score`:
  https://github.com/facebookresearch/fairseq
- **Prompting audio-LLMs with context (chat path, full prompt control).** Gemini
  audio understanding (verbatim + keyterms + JSON):
  https://ai.google.dev/gemini-api/docs/audio ;
  Qwen2.5-Omni chat-template keyterm prompting: https://github.com/QwenLM/Qwen2.5-Omni ;
  technical report: https://arxiv.org/abs/2503.20215 ;
  Omni cookbook prompt patterns: https://qwenlm.github.io/blog/qwen2.5-omni/

### 1.2 LLM post-correction safety

- GER over-correction risk (why we gate): https://arxiv.org/abs/2307.04172 ;
  HyPoradise N-best benchmark: https://arxiv.org/abs/2309.15701 ;
  noise-robust GER training: https://arxiv.org/abs/2401.10446 ;
  MoE task-guided correction: https://arxiv.org/abs/2411.05945 ;
  small corrector FlanEC: https://arxiv.org/abs/2501.12979
- **Directly maps to our S workstream:** PMF-CEC = phoneme fusion + selective
  (abstaining) decoding in one model: https://arxiv.org/abs/2506.11064 ;
  conservative data filtering for safety: https://arxiv.org/abs/2407.13300 ;
  multi-granularity phoneme/word GER: https://arxiv.org/abs/2507.09116 ;
  confidence rescoring (ELECTRA): https://arxiv.org/abs/2110.01857 ;
  G2P tool for phonetic gate: https://github.com/bootphon/phonemizer

### 1.3 Streaming + incremental correction

- Whisper streaming reference (stable-chunk practice): https://github.com/ufal/whisper_streaming ;
  simultaneous policies (wait-k, local agreement, re-translation):
  https://github.com/ufal/SimulStreaming ;
  2026 streaming eval toolkit: https://arxiv.org/abs/2512.17648
- Production streaming APIs: Deepgram live + interim/final:
  https://developers.deepgram.com/reference/speech-to-text-api/listen-streaming ;
  endpointing for stable commits: https://developers.deepgram.com/docs/endpointing ;
  ElevenLabs realtime STT: https://elevenlabs.io/docs/capabilities/speech-to-text ;
  Voxtral realtime/sub-200 ms: https://mistral.ai/news/voxtral ;
  Parakeet streaming family: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2 ;
  faster-whisper chunked serving: https://github.com/SYSTRAN/faster-whisper
- Cost/latency lever: cache stable context prefix per chunk — Anthropic:
  https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching ; OpenAI:
  https://platform.openai.com/docs/guides/prompt-caching
- Key constraint (see catalogue): OpenRouter STT is unary (60 s timeout, no
  streaming); streaming text comes only from the chat path (`stream:true` streams
  the answer, not partial transcripts). So: stream via local chunked Whisper or a
  chat-path audio model; batch keyterm ASR stays the accuracy arm.

### 1.4 Developer-dictation products

- **Wispr Flow:** per-app styles, auto-learned + team dictionaries, snippets,
  file-tagging in Cursor/Windsurf, 100+ langs; claims 4x faster; proprietary
  cloud stack. https://wisprflow.ai/ https://wisprflow.ai/vibe-coding
  https://docs.wisprflow.ai/
  https://techcrunch.com/2025/06/24/wispr-flow-raises-30m-from-menlo-ventures-for-its-ai-powered-dictation-app/
- **Superwhisper:** per-app Modes, custom Vocabulary, custom LLM per mode
  (GPT/Claude/Grok/Gemini/BYOK), selected-text/clipboard context, screen-aware
  Super Mode; publishes voice-model WER leaderboard (S1-Voice 6.6%); local
  Parakeet/Whisper + cloud Deepgram/ElevenLabs. https://superwhisper.com/
  https://superwhisper.com/docs https://superwhisper.com/docs/models/voice
  https://superwhisper.com/opencode
- **Spokenly:** Modes + AI instructions, dictionary/replacements, MCP server for
  coding agents, meeting recorder → local history; fully discloses engines (local
  Whisper + Parakeet; cloud via user keys); claims text "the moment you stop",
  mid-sentence language mixing. https://spokenly.app/ https://spokenly.app/docs
- **Aqua Voice:** "screen is its dictionary" (on-screen context), ~800-word
  dictionary, custom instructions, Codex integration; claims 5x faster, 2x
  accuracy. https://aquavoice.com/ https://aquavoice.com/guide
- **Willow:** auto-learning dictionary, per-app style memory, Scribe (intent →
  drafted docs), shortcuts; claims 200 ms text start, 3x accuracy; proprietary
  Frontier models. https://www.willowvoice.com/ https://www.willowvoice.com/developers
- **Cursor Voice Mode:** STT straight into Agent/Composer input, submit keywords,
  inherits agent codebase context; no published accuracy/latency.
  https://cursor.com/changelog/2-0
- **VoiceMode (OSS):** voice loop with Claude Code via MCP, swappable STT/TTS,
  local Whisper+Kokoro option. https://voicemode.dev/ https://github.com/mbailey/voicemode
- **Handy / Talon:** Handy = minimal offline push-to-talk, no dictionary/LLM
  layer (https://handy.computer/ https://github.com/cjpais/handy); Talon =
  programmable per-app voice commands, local engines (https://talonvoice.com/)
- Pattern across products: keyterm dictionary + app/screen context + LLM cleanup
  pass. Nobody publishes wrong-insertion rates; our S-gate + negative controls
  are the differentiator.

## 2. Ten ranked experiment designs for sprint 4

Metric frame (all on user's recordings, dev/test date splits from workstream R;
EN and NL/mixed scored separately): TermAcc, genuine wrong changes (gold only),
WER, agent-intent accuracy (W), Stop→text p50/p95. E1–E4 are must-runs.

1. **E1 — Keyterm bake-off on OpenRouter (U+T combined).** Hypothesis: passing
   top-20 ranked lexicon terms as native keyterms beats prompt-only biasing.
   Setup: shortlist from catalogue (scribe-v2, nova-3, voxtral-mini-transcribe,
   universal-3-5-pro, groq whisper-v3 `prompt`, gemini chat path) × keyterms
   on/off on silver dev split. Gain: +10–20 TermAcc pts (vendor kickers on proper
   nouns). Latency: ~0 (same call). Novelty: first apples-to-apples keyterm test
   through OR passthrough.
2. **E2 — Gated span correction (S default path).** Hypothesis: phonetic gate +
   acoustic verify cuts Sol's 12 genuine wrong to ≤2 keeping ≥50/55 hits.
   Setup: re-score saved sprint-2 Sol/Flash outputs offline with G2P distance +
   `--acoustic-verify`; case/format-only edits auto-safe. Gain: FA↓, hits kept.
   Latency: +50–150 ms local. Measure: hits kept vs FA removed curve.
3. **E3 — Streaming chunked local + tail-only cloud (V core).** Hypothesis:
   stable-chunk Whisper during speech leaves only the tail at Stop → ≤1.5 s.
   Setup: chunked faster-whisper (local) → stable chunks corrected incrementally
   with cached context prefix; at Stop send tail only to fastest cloud arm
   (groq turbo / gpt-4o-mini-transcribe / flash-lite). Gain: p50 Stop→text
   <1.5 s. Measure: end-to-end Stop→editable p50/p95 per clip.
4. **E4 — Dutch/code-switch arm.** Hypothesis: auto-detect + explicit `nl` arm
   fixes English-forced errors. Setup: every clip × (auto, `en`, `nl`) on
   mai-transcribe-2 (one price-probe call first — catalogue warns $/s mis-scaled),
   scribe-v2, chirp-3, gpt-4o-transcribe. Gain: NL/mixed TermAcc from ~0.
   Latency: parallel arms, take fastest agreeing. Measure EN vs NL/mixed split.
5. **E5 — Audio-LLM transcribe-by-prompt vs STT endpoint.** Hypothesis: chat-path
   audio models with "transcribe verbatim, prefer these spellings: …" beat STT
   keyterms on rare identifiers. Setup: gemini-3.1-flash-lite / gpt-audio-mini /
   voxtral-small-chat vs best E1 STT, same keyterms. Gain: +5–10 pts on
   identifier-heavy clips. Latency: +0.3–0.8 s; keep as accuracy arm.
6. **E6 — Hotword-weighted local Whisper (fast local biasing).** Hypothesis:
   faster-whisper `hotwords` with ranked lexicon recovers candidates locally,
   fixing the 72/86 no-candidate gap without cloud. Setup: top-16/64 lexicon as
   hotwords, weight sweep on dev. Gain: local hits up, zero cloud cost.
   Latency: ~0. Measure: candidate coverage + TermAcc vs FA.
7. **E7 — ★ NOVEL: phonetic pre-filter for keyterm ranking.** Hypothesis: ranking
   lexicon by embedding similarity picks semantically near but phonetically far
   terms; G2P-distance re-rank of the top-64 to top-20 boosts keyterm hit-rate.
   Setup: embedding-rank → phonetic re-rank vs embedding-only, same ASR arm.
   Gain: +3–8 pts with fewer keyterm slots. Latency: ~10 ms local.
8. **E8 — ★ NOVEL: two-voice verify (cheap acoustic second opinion).**
   Hypothesis: a second cheap ASR (groq turbo, $0.00003/10 s clip) as the S-gate
   voter catches LLM insertions the teacher-forced verifier misses. Setup: accept
   Sol span only if second engine's transcript contains it within phonetic
   threshold. Gain: FA↓ with no extra latency (parallel call). Measure: FA removed
   vs hits lost.
9. **E9 — ★ NOVEL: agent-intent arbitration loop (W as scorer AND gate).**
   Hypothesis: asking the coding LLM "which identifier did the user mean given
   this thread?" is a better arbiter than string similarity. Setup: uncertain
   spans → coding LLM picks from phonetic-shortlisted candidates with thread
   context; abstains when unsure (marked inline for agent). Gain: intent accuracy
   up, wrong insertions → ~0 (abstain instead). Latency: +0.5–1 s, only on
   uncertain spans.
10. **E10 — ★ NOVEL: personal confusion memory (X bootstrap).** Hypothesis: the
    user's repeat confusions (e.g. accent-specific) dominate errors; a heard→
    confirmed map from review-pack answers pre-biases both keyterms and the
    S-gate. Setup: ingest explicit accept/reject + review answers only; feed
    into lexicon weights and phonetic priors; time-split eval. Gain: compounding
    TermAcc on later clips. Latency: ~0 (lookup). Never learn from unchecked
    sent messages.
