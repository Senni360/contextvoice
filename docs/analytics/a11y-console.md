# Web console accessibility pass (a11y-console)

**Question:** Is the local review console (`/console/`) keyboard-usable and reasonably accessible at 320–1280 CSS px?

**Scope:** Static review of `web/index.html`, `console.css`, `console.mjs`, `review.mjs` on `main` tip `f19e4f9`. Dynamic checks via `tests/web_review` synthetic ASGI + Playwright (Chromium headless). Live `http://127.0.0.1:8765` was **down** at test time; mock server is equivalent UI/assets.

**Method:** WCAG-oriented manual audit; computed placeholder contrast; Playwright Tab/skip-link, format radios, review shortcuts (`K`), focus rings, tab-order snapshot at 1280×800, 390×844, 320×640. Evidence: `D:/contextvoice-data/analytics/a11y-console/evidence/playwright-a11y.json`.

**Results (33/36 automated checks passed):**

| Area | Verdict |
| --- | --- |
| Labels & landmarks | Pass — skip link present, `lang=en`, sections labelled, file/repo labels, `role=status` on notices |
| Focus visibility | Pass — `:focus-visible` 3px green outline on controls and transcript |
| Placeholder contrast | Pass — repo placeholder **5.804:1** (`--muted` on `--surface`); Oct review P1 (`#72766b`) fixed on main |
| Keyboard task flow | Pass — ArrowRight on format radios; `K` on focused review row; choice buttons keyboard-activatable |
| Skip link behavior | **Fail** — `#workspace` `<main>` is not focusable; Enter after skip does not move focus into workspace (3/3 viewports) |
| Heading outline | **Minor** — DOM order: `H3` empty-state / alternatives, then later `H2` “Service readout” (SR outline jumps backward) |
| Touch targets | **Minor** — `.text-button` ~13px type + 7×3px padding; primary `.button` min-height 43px OK |

**Product meaning:** Console is usable without a pointer for the core review loop once focus reaches controls; the skip link is visually correct but does not complete the bypass for keyboard-only users. No new P0; one fix-worthy gap before calling keyboard access “complete.”

**Recommended next steps:**

1. Add `tabindex="-1"` to `#workspace` (or focus first control after skip) and add a Playwright assertion to `web_review`.
2. Move “Service readout” above transcript panel or demote to `h3` under a single page `h2` group for cleaner SR outline.
3. Increase `.text-button` hit area to ≥24×24 CSS px on narrow breakpoints (padding/min-height, not font size alone).
4. Optional: `aria-readonly="true"` on transcript until user explicitly edits, or document in `aria-describedby` that manual edits affect Copy only.

**Re-run:** `python D:/contextvoice-data/analytics/a11y-console/run_a11y_pass.py` (one Python process + Node; exits automatically).
