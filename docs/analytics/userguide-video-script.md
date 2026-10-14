# User-guide video script: ContextVoice in T3 (2-min, no recording)

## Question
What should a narrator say and show in a 2-minute demo of ContextVoice dictation
in the T3 mic fork, without recording any new audio or showing private data?

## Method
Skimmed `docs/T3_MIC.md`, `docs/QUICKSTART.md`, `docs/APP_T3.md`, `docs/REPORT2.md`
in this worktree. No audio, GPU, model, or paid API used. No private T3/Handy/
Spokenly/Wispr data opened. Numbers below are public figures already in T3_MIC.md.

## 2-minute script (~260 words, read at ~130 wpm)
- **0:00–0:15 — Hook.** "Talk to your coding agent. ContextVoice turns speech
  into editable composer text inside T3 — it never presses Send."
- **0:15–0:35 — Setup in one line.** "A local server does Whisper transcription
  with your repo and thread as context. The T3 fork adds a mic button to the
  composer. Click it, speak, click Stop."
- **0:35–1:05 — The demo beat.** "Say: 'Rename use state in Auth Provider.'
  Watch the composer: the heard text lands as editable text, with uncertain
  spans highlighted — heard wording, alternatives, and the chosen output side
  by side. You edit, then send only when you are happy."
- **1:05–1:30 — Why context matters.** "Without context, 'you state' stays
  broken. With the thread and repo terms, the corrected path returns the real
  identifiers. The review panel keeps the evidence, so a wrong guess is visible
  instead of silent."
- **1:30–1:50 — Safety.** "Local-first: audio stays on loopback. Cloud
  correction is a separate explicit opt-in on an approved fixture only, and it
  sends text plus context — never audio. Cancel discards; switching threads
  discards the pending take."
- **1:50–2:00 — Close.** "Speak, review, then send. Docs: T3_MIC.md and
  QUICKSTART.md. Try the local preset first."

## Shot list (still frames / screen capture cues, no recording needed)
1. T3 fork composer with mic button idle (callout: never sends).
2. Mic recording state + Stop button (callout: 55 s cap, Cancel discards).
3. Composer after Stop: inserted text + Last-dictation evidence panel.
4. Close-up of uncertain-span highlight: heard vs alternatives vs choice.
5. Side-by-side: plain heard text vs context-corrected identifiers.
6. Server terminal: local-only health flags (`local_only=true`).
7. Cloud opt-in label close-up: "approved fixture only" (if mentioned).
8. Docs end card: file names T3_MIC.md / QUICKSTART.md.

## Numbers (public, from T3_MIC.md — set expectations honestly)
- Local preset, seeded speech, empty thread: heard "Rename you state an auth
  provider", Stop→editable composer ~1449 ms (single warm run).
- Same voice, 3 prior msgs / 5 terms: local returned 1/2 identifiers in
  ~1008 ms; approved-fixture Sol correction returned 2/2 in ~4427 ms.
- These are single-run observations, not latency distributions; physical human
  microphone capture is unverified. Say so on camera.

## What it means for the product
- Demo the loop (speak → review → edit → send), not accuracy claims.
- The evidence panel is the differentiator: every correction shows its work.
- Lead with local-only safety; present cloud as opt-in fixture, not default.

## Next steps
1. When real Sprint 3 numbers land, swap the two latency/accuracy lines.
2. If annotated-output mode (W) wins, add one 10 s shot of the agent reading
   the marked spans.
3. Keep review-pack clips and private threads out of the video.
