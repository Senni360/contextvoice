# Independent application review, round 3

2026-10-12; worker `w/review-app3`. Read `docs/TEAM.md` and
`docs/ARCHITECTURE.md` fully. Initial main/base: `95f401c`.
Changes are restricted to `tests/app_review/`, `docs/REVIEW_APP2.md`, and
this report. Source and other workers' checkouts remain read-only.

## Original brief and review continuity

Independently audit Windows push-to-talk; clipboard, focus and modifiers;
shutdown and model-thread ownership; HTTP admission/cache concurrency;
cloud, remote and paste opt-ins; and Rich decoder routing. Use offline
fakes only: no real GPU/models/microphone/OS clipboard/paste, installs,
secrets, network, LLM calls, subagents, or main pushes. Spend cap: $0.

Round 2 (`w/review-app2`, report restored verbatim) collected 40 cases:
33 passed and seven strict xfails. Findings: R1 shutdown during modifier
wait still pastes (P1); R2 aborted copy overwrites previous clipboard (P2);
R3 advertised conservative fallback rewrites `use state`/`click house` (P1);
R4 repeated async cancellation releases admission during native work (P2).

Owner response: `w/app-safety`, commits `72ca124`, `97c0b69`, `95a51a2`:
thread-safe shutdown event, sequence-based clipboard ownership with conditional
restore, and repeated cancellation drain. Owner reported 171 passing cases,
including all 40 independent cases with `--runxfail`. Guarded fusion and
app polish are on main; safety merge is `ffb2aff`. Lead supplied a 926-pass
merged-suite result; that number is prior evidence, not this review's measurement.

## Verified closure of prior findings

Before editing any marker, all original 40 cases passed against this checkout
with `--runxfail` in 1.60 s. Evidence:
`D:/contextvoice-data/runs/review-app3/prior-runxfail.txt`.
Only the four decorators covering seven proven failures were removed.
R1-R4 are closed on this merged snapshot. Historical round-2 text is preserved.

## Pending work and limits

The optional warm-model owner `w/model-residency` is still editing; its initial
branch tip is `95a51a2`. Independent read-only testing awaits a committed
candidate. Verify opt-in-only idle GPU retention, owner-thread session entry
and exit, and exception/shutdown/cancellation lock cleanup when ready.

Foreground/focused HWND is a coarse guard: DOM composers/tabs sharing HWNDs,
focus leaving and returning between samples, and final check-to-key races remain
outside its guarantee. Actual hardware, OS timing and model quality/latency
are unmeasured. New dependencies: none; shared-file changes: none; spend: $0.
