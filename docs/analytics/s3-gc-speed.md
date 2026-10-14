# Group C speed (`w/s3-gc-speed`)

## Question
Can one guarded cloud audio-LLM call hit Stop→editable JSON under ~1.5 s p50 on dev clips while keeping strict span anchors and a $2 tag cap?

## Method
- Immutable clip selection under `D:/contextvoice-data/sprint3-groups/C/speed/selection.json` (public hard-human + all U prior-context rows).
- One clip per process step; `llm.chat` tagged `s3-gc-speed`, `budget_usd=2.0`; at most two distinct models raced per clip, both settled (no cancel).
- Latency scope: audio read through JSON parse; context built before timer; composer excluded.
- Offline transport: edge trim + WAV bytes + single-thread Opus encode benchmark (live Opus blocked by shared validator).
- Canonical `{text,spans}` contract (`group_c_speed_contract.py`) with legacy `{heard_text,final_text,uncertain_spans}` parse-only fallback.

## Numbers (2026-10-14)
- Pre-contract dev pilots (`dev-*-pilot`, 4 balanced dev clips each): **1/4 valid JSON** per arm; p50 client latency ~17–22 s on the single valid row; **3/4 unknown** (`span_anchor` parse failures).
- Post-contract smoke (`dev-canonical-r2` / `test-canonical-r2`, 2 clips each): **1/2 valid**; dev p50 ≈ **19.4 s**, test p50 ≈ **16.8 s** (n=1); unknown rows excluded from TermAcc via `strict_term_fa_unknown_rows`.
- Tagged spend on canonical arms ≈ **$0.0011**; full pre-contract pilots ≈ **$0.003** additional.
- Opus offline: **65** clips encoded; live upload remains WAV-only.

## Product read
- Latency is dominated by cloud audio-LLM turnaround, not local trim/encode.
- Strict final-text anchors reject most model spans today; pilots are **latency upper bounds**, not accuracy baselines.
- Racing two models doubles paid calls per clip; cap discipline requires new arm names, no reruns.

## Next steps
- Re-run dev with frozen canonical prompt/schema (`dev-canonical-r2`), freeze policy, then a bounded test split.
- Wire product Stop→editable timing when V replay lands; keep unknown rows out of TermAcc denominators.
- Opus transport stays offline until shared audio validator allows non-WAV.
