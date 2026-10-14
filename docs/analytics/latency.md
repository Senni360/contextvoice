# Latency analytics (agent: latency)

Generated UTC: 2026-10-14T17:48:52Z

## Question
Can ContextVoice reach **Stop → editable text ≤ 1.5 s p50** on real dictation paths?

## Method
Aggregate sprint 1–3 public artifacts: `D:/contextvoice-data/runs`, `sprint3-coordination/*.json`, and `docs/REPORT*.md`, `HYBRID2.md`, `T3_MIC.md`. Distinguish **measured E2E**, **measured component**, and **replay estimates**. Rebuild: `python scripts/build_latency_dashboard.py`.

## Headline numbers (p50 ms unless noted)

| Path | Kind | n | p50 | p95 | Boundary |
|---|---|--:|--:|--:|---|
| Warm local Whisper HTTP (balanced TECH, sprint 2) | measured_component | — | 427 | 589 | HTTP ASR request wall |
| Acoustic proposal verify (warm real batch) | measured_component | 4 | 461 | 695 | Proposal scoring component only |
| Incremental correction tail (Groq, saved Scribe ASR) | measured_component | 16 | 587 | — | New stable suffix → corrected text |
| Incremental correction tail (Cerebras, saved Scribe ASR) | measured_component | 16 | 596 | — | New stable suffix → corrected text |
| Local Whisper streaming (paced replay) | measured_component | 5 | 643 | 1132 | Stop → returned local text (no correction, no composer) |
| Batch cloud ASR (nvidia/parakeet-tdt-0.6b-v3) | measured_component | 16 | 879 | 1205 | Encode + upload + ASR → text (batch) |
| Batch cloud ASR (assemblyai/universal-3-5-pro) | measured_component | 16 | 897 | 1858 | Encode + upload + ASR → text (batch) |
| Batch cloud ASR (mistralai/voxtral-mini-transcribe) | measured_component | 16 | 979 | 1506 | Encode + upload + ASR → text (batch) |
| T3 mic fork browser (warm single sample) | measured_e2e | 1 | 1008 | 1448 | Browser Stop → editable composer |
| Batch cloud ASR (openai/gpt-transcribe) | measured_component | 16 | 1115 | 1544 | Encode + upload + ASR → text (batch) |
| Cloud Scribe overlapping chunks (paced replay) | measured_component | 12 | 1154 | 1902 | Last audio sample → backend text |
| Product pipeline local DEV (paced saved audio) | measured_e2e | 6 | 1254 | 3876 | paced savedaudio Stop-lastPCMupload through HTTP editableDOM+paint |
| Incremental correction tail (Lite, saved Scribe ASR) | measured_component | 16 | 1429 | — | New stable suffix → corrected text |
| Gemini 3.1 Lite ASR (fresh TEST HTTP) | measured_component | 219 | 1567 | 2083 | Cloud ASR client wall |
| Agent-mode render call (sonnet, shared-U pilot TEST) | measured_component | 8 | 1933 | 2510 | Cloud agent identifier pass (not Stop→editable) |
| One-shot Gemini audio ASR (balanced client) | measured_component | — | 2143 | 10434 | Cloud audio LLM client wall |
| Gemini Flash spans resolver (fresh TEST) | measured_component | 45 | 2200 | — | Client resolver wall |
| Scribe chunks + gated incremental correction (DEV) | measured_component | 6 | 2370 | 3488 | Stop → returned corrected text (no browser paste) |
| Agent-mode render call (sol, shared-U pilot TEST) | measured_component | 8 | 2495 | 3985 | Cloud agent identifier pass (not Stop→editable) |
| Product cloud chunks TEST console (paced) | measured_e2e | 6 | 2530 | 7015 | saved audio Stop/encoding to editable DOM and painted frame |
| Incremental resolver on paced real audio (warm) | measured_component | 4 | 2786 | 4296 | Stop → returned text (streaming + correction) |
| Sol generative resolver (text, sprint 2 balanced) | measured_component | — | 3000 | — | Client resolver wall |
| Hybrid saved-local + cloud (hard-clip serial replay estimate) | replay_estimate | 6 | 3170 | 30750 | Estimated serial local then cloud |

## Top 5 savings (estimated)

1. **Skip cloud correction when no prior context** — ~2170 ms. V-fast cloud-gated DEV: no-prior p50 1239 ms vs prior-context p50 3407 ms.
2. **Use fast pinned correction (Groq/Cerebras) vs Gemini Lite** — ~830 ms. Public fixture tail p50 ~587–596 ms vs Lite tail ~1429 ms.
3. **Stream local Whisper during speech (tail-only at Stop)** — ~600 ms. Local streaming stop p50 643 ms vs product local E2E p50 1254 ms (different boundaries, overlapping work).
4. **Prewarm model owner before Stop measurements** — ~23000 ms. V-stream cold failures; warm startup 23.7 s excluded from stop stats but blocks first clip.
5. **Prefer AssemblyAI batch vs slow Gemini raw on same clips** — ~18000 ms. U-eval dev p50 ~897 ms (assemblyai) vs ~19 s (gemini-3.1-flash-lite raw).

## Paths that can realistically hit ≤ 1.5 s

- Local streaming + minimal paste, no correction: component p50 643 ms; E2E not fully measured yet.
- Product pipeline local DEV (paced saved audio) (p50 1254 ms, n=6)
- Product local paced Stop→editable p50 1254 ms — nearest measured E2E; needs physical mic confirm.
- T3 mic fork browser (warm single sample) (p50 1008 ms, n=1)

## Recent w/s3-* latency commits

- `eb109bf` Add sprint latency waterfall dashboard and collector.
- `8aa11bc` fix: align S-gate silver voting and U-eval wall latency with sprint contracts
- `5b331a7` Publish measured warm acoustic latency and independent silver limits
- `5d2768e` merge: per-stage ASR timing and all-attempt latency aggregates
- `f86ee67` Record real intent pilot latency and keep gold and mode claims pending
- `b8ad2b0` Report real auto-language streaming replay latency and limits
- `2d0ecd4` Record actual ranked hybrid TEST results without warm latency claims
- `29b354b` Record transport latency and safe provider telemetry separately

## Product meaning
Streaming local ASR already meets the stop tail budget in replay, but integrated Stop→editable is still ~1.25–2.5 s on paced product paths once HTTP + DOM are included. Full-quality cloud correction remains >2 s p50.

## Next steps
Finish physical mic Stop→editable on warmed local streaming; keep correction off the hot path for no-context utterances; publish stage fields on all u-eval rows.
