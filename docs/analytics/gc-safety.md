# Group C safety harness (offline)

Current adapter, provenance fixes and measured aggregate report:
[Group C safety](../ideas/group-C-safety.md). The old 22-test checkpoint below is
preserved; current focused suite has 31 tests.

## Question

Can we score one-shot cloud transcripts and corrector outputs without leaking private text, crediting failed runs as ASR hits, or treating provisional silver as calibrated truth?

## Method

- `scripts/group_c_safety.py`: manifest/reference export, structured-response parse/render, WER/FA plus **strict case-sensitive** token deltas, uncertainty-as-disagreement proxy, and optional external span calibration (explicit review labels only).
- `scripts/group_c_safety_canonical_controls.py`: 632-clip false-insertion control bank (strict + lenient token modes); traps vs terms vs other tokens.
- `scripts/group_c_safety_final_schema.py`: final-text-anchored JSON schema and context allowlist for inference payloads (no labels/baselines in context).
- Synthetic pytest fixtures only (`tests/group_c_safety/test_safety.py`); no model calls in CI path.

Private silver uses **family-excluded** medoid references (`exclude_families={family}`) and rejects dependent labels (same-family app/T3 text).

## Numbers (offline, 2026-10-14)

| Check | Result |
| --- | --- |
| Control bank size | 632 clips |
| Dutch-mixed stratum | 68 clips |
| Scorer identity pass (strict) | 632/632 unchanged; 0 trap changes |
| Scorer adversarial mutation | Non-zero trap changes (validates sensitivity) |
| Unit tests | 22 passed |

Full control aggregates live at `D:/contextvoice-data/sprint3-groups/C/safety/controls/audit.json` (not committed).

## Product meaning

- **False insertion guardrail**: case flips like `rust`→`Rust` count as inventory FA under strict scoring, matching resolver/control philosophy.
- **Failure policy**: missing/invalid one-shot JSON yields empty heard/final for scoring; saved ASR baseline is reported separately—no free WER credit on transport failures.
- **Uncertainty UI**: annotated render uses JSON-escaped `[maybe: …]`; metrics score heard backbone only (alternatives are not committed words).
- **Privacy**: CLI prints categorical status only; artifacts stay on `D:/contextvoice-data/sprint3-groups/C/`.

## Recommended next steps

1. Lead (`w/s3-gc-summary` / models recovery): when frozen `outputs.jsonl` lands under `C/models/`, run `group_c_safety.py score` per manifest/family arm (no duplicate runners).
2. Re-run `group_c_safety.py controls --predictions …` on saved corrector outputs for the 632-bank audit.
3. Optional: `prepare` to refresh manifests after source hash changes; keep single Python process and targeted pytest only.
