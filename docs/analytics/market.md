# Market analysis: ContextVoice as a product (2026-10-14)

Question: where would a repo+agent-aware voice layer for coding agents sit vs incumbents?
Method: vendor pricing/docs fetched 2026-10-14 (mark VC = vendor claim); user's own
configs from `docs/ideas/m-appdicts.md` (branch w/s3-m-appdicts); ledger `D:\contextvoice-data\runs\spend.jsonl` + REPORT2.

## Comparison (VC = vendor claim, SP = Spokenly comparison page)

| App | Platforms / price | Engine | Context / agent integration |
|---|---|---|---|
| Wispr Flow | Mac/Win/iOS/Android; free caps (2000 wk desk VC), Pro $12-15/mo [1] | Proprietary cloud; polish via cerebras/gpt-oss, gpt-5-nano (user log) | Dictionary+snippets, auto-learn words, app-aware; Notetaker MCP (notes only); no offline |
| Superwhisper | Mac/Win/iOS; free small models, Pro $8.49/mo, lifetime $249.99 [2] | Local Whisper + cloud (GPT-5/Claude/Grok per-mode, BYOK needs Pro) | Custom vocab, per-app modes; no agent MCP; SOC2 ent. |
| Spokenly | Mac/Win/Linux/iOS; free local+BYOK, Pro $9.99/mo [3] | Local Whisper/Parakeet; BYOK cloud (user: mai-transcribe-2 + gpt-oss-120b); coding-mode prompt | Custom dictionary; MCP voice-input (macOS sideload: Claude Code/Codex/Cursor); Agent mode |
| Handy (user's) | Mac/Win/Linux; free, MIT, ~17k stars [4] | Local whisper-large-v3 Q5_K_M; post-process Claude Haiku 4.5, 15 custom words (user config) | 15-word vocab only; no repo/agent awareness; offline-only |
| Aqua Voice | Mac/Win/iOS/Android; free 1000 words once, Pro $8-10, Max $24-30/mo [5] | Proprietary Avalon; 97.4% term-acc VC; 450ms-1s VC; 49 langs | Screen-aware formatting VC, 800-entry dict, remote MCP (dict/history/settings), CLI+skill |
| Willow | Mac/Win/iOS; free mini-model, Pro $12-15, Biz $28-35/mo [6] | Frontier Mini/Pro VC; 200ms appear VC; offline mode | Auto-learn dictionary, style memory; no repo/agent MCP |
| MacWhisper | Mac+iOS; ~$69 once / $30/yr [7] | Local Whisper/Parakeet; BYOK needs Pro | Batch/file transcription; no agent integration |
| VoiceInk | Mac (Apple Silicon) + iOS; $25-49 once, GPLv3 [8] | Local Whisper/Parakeet; BYOK after purchase | Power Mode (app+URL switching); no agent MCP |
| Talon | Mac/Win/Linux; free, plus via Patreon | Local (Vosk/Wav2letter lineage) + command engine | Full voice-code grammar, scriptable; steep setup; no LLM-agent link |
| Cursor/Windsurf/Claude Code | Bundled, no separate price | Native mic/voice options vary by IDE release | Agent-native by definition, but dictation quality is basic OS-level |
| OS dictation | Free, built-in | Apple/Windows/Microsoft cloud | No vocab, no code/agent awareness |

2026 entrants pattern: MCP is the new battleground (Aqua remote MCP, Spokenly sideload MCP,
Wispr Notetaker MCP) — but all expose notes/history, none inject live repo/agent-chat context.

## Gaps ContextVoice uniquely fills

1. Live agent-chat context (strictly prior T3 messages) as ASR bias + resolver input — nobody does this.
2. Repo lexicon (symbols, spoken forms, phonetic keys, cloud keyterm biasing) — competitors have flat dictionaries.
3. Heard-first safety gate (phonetic + acoustic verify): 0 genuine-new-error default vs Sol's 12/85 in REPORT2.
4. Agent-readable uncertain-span output (W workstream) — dictation that asks the agent, not just types.
5. Local-first + per-request cloud: full pipeline stays working offline, cloud is per-dictation opt-in.

## Positioning options

A. "Voice layer for coding agents" (plugin/skill for T3, Claude Code, Cursor): smallest market, sharpest edge.
B. "Pro dictation for developers" (standalone app): fights Wispr/Aqua/Willow head-on; needs polish parity.
C. Hybrid (recommended): free local-first app + paid cloud context tier; MCP skill as wedge into A, app for B.

## Pricing sanity vs our cloud cost

Ledger (7326 settled, $7.11 total): ASR scribe avg $0.00021, Gemini-flash-lite $0.00009-0.00027,
flash resolver ~$0.00015-0.0006, Sol quality $0.0024/dictation. REPORT2 settled sprint $3.90.
Fast pipeline ≈ $0.0003-0.001/dict; quality ≈ $0.003. At 100 dicts/day: ~$1-9/mo cost.
A $8-12/mo Pro (Aqua/Spokenly/Willow band) carries 2-10x margin; BYOK tier can be $0+usage.

## Top 5 features that would make the user switch

1. Stop→text ≤1.5s p50 with code terms right first time (user: only speed+accuracy matter).
2. Repo-aware terms (useState, Tailwind classes) without manual dictionary upkeep — beats Handy's 15 words.
3. Agent-chat-aware correction: "the agent got what I meant on first send," incl. Dutch/mixed (user langs en/nl).
4. Zero-edit safety: heard-first default that never invents identifiers (Wispr/Spokenly cloud polish can).
5. Works in the agent composer directly (T3 mic fork / MCP), no copy-paste; offline fallback when cloud fails.

Next: validate 1-3 on the 40-clip review pack; price test $8 vs BYOK-free after gold accuracy lands.

Sources: [1] wisprflow.ai/pricing [2] superwhisper.com + spokenly.app/comparison/superwhisper
[3] spokenly.app/pricing [4] spokenly.app/comparison/handy + m-appdicts.md [5] aquavoice.com/pricing,/mcp
[6] willowvoice.com/pricing [7] spokenly.app/comparison/macwhisper [8] spokenly.app/comparison/voiceink.
Talon: talonvoice.com. All prices/claims as fetched 2026-10-14; VC-marked items unverified.
