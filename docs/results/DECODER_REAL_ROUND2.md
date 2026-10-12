# Decoder round two: measured real audio, 2026-10-12

The frozen, dev-tuned recognized-phone decoder does **not outperform the no-phone context method on the nine pilot test utterances**. It recovers 3/10 terms versus 2/10 with phones without an LLM, 4/10 with no-phone lexical LLM selection, and 0/10 baseline/n-best. False terms remain. Trie biasing demonstrates no held-out target recovery. These are exploratory measurements on synthetic audio, not a validated product accuracy gain.

## Inputs and frozen protocol

All 30 pilot utterances have genuine CT2 beam n-best hypotheses and independent recognized wav2vec2 ONNX phones. The phonetics worker's cache is `D:/contextvoice-data/runs/phonetics-real/cpu-onnx`; source model `facebook/wav2vec2-xlsr-53-espeak-cv-ft`, exported checkpoint `iwillsolvehardestproblem/wav2vec2-xlsr-53-espeak-cv-ft-onnx`, revision `1bc86aec48933fdced56df9e16bc132152d208e8`. Every phone sidecar's encoded-WAV SHA-256 matches the ASR recording and manifest. No reference-G2P phones enter inference.

Pilot selection: all 21 dev rows (39 target occurrences), then all 9 test rows (10). Context comes only from independent context files. Reference/targets enter scoring after prediction. The pilot is small and uses synthetic voices; its test repositories differ from dev. Full 600-row corpus and human recorded datasets are not evaluated here.

Dev grid: distance 0.20/0.30/0.40 × replacement score 0.60/0.72/0.82 × acoustic gain 0/0.04/0.10 × coverage 0.50/0.15/0.05. Frozen choice `[0.2, 0.6, 0.04, 0.15]` in that order; n-best LLM weight `1.25`. Objective: recovered terms minus twice false terms, then fewer word errors. Tie order favors stricter coverage/distance. The phone policy is tuned using the deterministic phone-only method; LLM prompts/source ablations are fixed. No test-driven threshold or source-ablation selection is reported as the headline.

Metrics use shared `eval.metrics.score_text`: case-sensitive word-bounded literal target matches; distinct false context terms; NFKC/lowercase/Unicode-punctuation removal WER. Symbols such as `+` remain, unlike the first-wave legacy decoder runner. Prior legacy WER numbers and provisional loose-gate runs are not directly comparable to this final report.

## Pilot dev (21 utterances)

| Method | Terms | False terms / utterance | WER | Stage p50 ms | Recorded LLM call p50 ms |
|---|---:|---:|---:|---:|---:|
| CT2 tiny.en ASR | 12/39 | 0.0000 | 68/248 = 0.2742 | 1087.1 | N/A |
| Context LLM n-best | 13/39 | 0.0000 | 64/248 = 0.2581 | 0.5 | 1860 |
| No-phone lexical mapping (recorded fusion revision) | 30/39 | 0.1429 | 41/248 = 0.1653 | 3.2 | N/A |
| No-phone lexical candidates + LLM | 30/39 | 0.0000 | 41/248 = 0.1653 | 0.5 | 1380 |
| Recognized phones, no LLM | 18/39 | 0.0000 | 63/248 = 0.2540 | 54.7 | N/A |
| Production raw decoder (50% coverage) | 12/39 | 0.0000 | 68/248 = 0.2742 | 0.2 | N/A |
| Recognized phones + full context + LLM | 23/39 | 0.0000 | 56/248 = 0.2258 | 54.7 | 2277 |
| Phone LLM: term context only | 23/39 | 0.0000 | 56/248 = 0.2258 | 54.7 | 1193 |
| Phone LLM: summary/snippets only | 22/39 | 0.0000 | 57/248 = 0.2298 | 54.7 | 1203 |
| Phone LLM: no selection context | 19/39 | 0.0000 | 60/248 = 0.2419 | 54.7 | 1161 |
| N-best LLM without context | 13/39 | 0.0000 | 64/248 = 0.2581 | 0.5 | 1603 |
| Wrong context lexical control | 12/39 | 0.0000 | 68/248 = 0.2742 | 0.0 | 1205 |
| Reversed recognized symbols control | 12/39 | 0.0000 | 68/248 = 0.2742 | 47.4 | N/A |

## Pilot test (9 utterances; frozen policy)

| Method | Terms | False terms / utterance | WER | Stage p50 ms | Recorded LLM call p50 ms |
|---|---:|---:|---:|---:|---:|
| CT2 tiny.en ASR | 0/10 | 0.1111 | 38/96 = 0.3958 | 1467.9 | N/A |
| Context LLM n-best | 0/10 | 0.1111 | 38/96 = 0.3958 | 0.5 | 1438 |
| No-phone lexical mapping (recorded fusion revision) | 4/10 | 0.6667 | 30/96 = 0.3125 | 2.1 | N/A |
| No-phone lexical candidates + LLM | 4/10 | 0.4444 | 30/96 = 0.3125 | 0.5 | 1133 |
| Recognized phones, no LLM | 2/10 | 0.3333 | 35/96 = 0.3646 | 75.2 | N/A |
| Production raw decoder (50% coverage) | 0/10 | 0.1111 | 38/96 = 0.3958 | 0.2 | N/A |
| Recognized phones + full context + LLM | 3/10 | 0.3333 | 35/96 = 0.3646 | 75.2 | 1362 |
| Phone LLM: term context only | 4/10 | 0.3333 | 32/96 = 0.3333 | 75.2 | 1177 |
| Phone LLM: summary/snippets only | 4/10 | 0.3333 | 32/96 = 0.3333 | 75.2 | 1525 |
| Phone LLM: no selection context | 3/10 | 0.2222 | 34/96 = 0.3542 | 75.2 | 1187 |
| N-best LLM without context | 0/10 | 0.1111 | 38/96 = 0.3958 | 0.4 | 1340 |
| Wrong context lexical control | 0/10 | 0.1111 | 38/96 = 0.3958 | 0.0 | N/A |
| Reversed recognized symbols control | 0/10 | 0.1111 | 38/96 = 0.3958 | 73.7 | N/A |

Stage p50 values above are measured posthoc replay wall times, including candidate generation and cache reads. **They are not fresh LLM latency or fresh end-to-end latency.** The separate recorded-call column uses unique original shared-client request timings (including network and shared-ledger lock waiting), recovered from exact-request caches. ASR stage values are historical real CT2 measurements. Phone acoustic inference is historical too: phonetics reports 30 clips / 161.32 audio seconds, warm phone p50 1782.9 ms, warm median RTF 0.3231 (worker used four threads). Decoder-owned acoustic jobs use at most two threads. Medians must not be summed to claim end-to-end speed.

## CTC eligibility and abstention

- dev: production word-window reasons `{'low_union_coverage': 261, 'eligible': 14, 'zero_or_invalid_word_duration': 3, 'low_phone_confidence': 3, 'no_midpoint_phones': 2}`; research reasons `{'eligible': 249, 'low_union_coverage': 26, 'zero_or_invalid_word_duration': 3, 'low_phone_confidence': 3, 'no_midpoint_phones': 2}`.
- test: production word-window reasons `{'low_union_coverage': 108, 'low_phone_confidence': 1, 'eligible': 6, 'zero_or_invalid_word_duration': 2, 'no_midpoint_phones': 1}`; research reasons `{'eligible': 109, 'low_phone_confidence': 1, 'low_union_coverage': 5, 'zero_or_invalid_word_duration': 2, 'no_midpoint_phones': 1}`.

The production 50% coverage default abstains on all 30 pilot utterances. Valid CTC spike runs exclude blank frames; low union coverage does not mean absent speech. The research 15% gate is a dev-tuned diagnostic, not a changed production default. Per-word artifacts include timing windows, recognized counts/confidence, union coverage, expected count from **ASR G2P only** (diagnostic, not acoustic evidence), and abstention reasons. Candidate artifacts include phone distances, source, term source and selected constraint score.

The provisional 5%-coverage/0.30-distance run recovered 7/10 test terms; the calibrated 15%-coverage/0.20-distance policy recovered 3/10. The earlier observation is retained at `pilot-phone-test.json`, but was superseded by the broader dev calibration, not selected for a positive headline. This sensitivity and remaining false terms prevent a robust win claim.

## Negative controls and context ablations

All 250 control clips have real cached ASR. Held-out control evaluation uses all 138 test clips (69 clean/noise pairs); 30 target occurrences. Those 138 rows have no phone sidecar in this full run, so missing-phone abstention scores are not acoustic-method accuracy.

| Method | Terms | False terms / utterance | WER | Stage p50 ms | Recorded LLM call p50 ms |
|---|---:|---:|---:|---:|---:|
| CT2 tiny.en ASR | 0/30 | 0.0000 | 63/936 = 0.0673 | 528.1 | N/A |
| Context LLM n-best | 0/30 | 0.0000 | 58/936 = 0.0620 | 8.7 | 1346 |
| No-phone lexical mapping (recorded fusion revision) | 6/30 | 0.6667 | 115/936 = 0.1229 | 0.4 | N/A |
| No-phone lexical candidates + LLM | 6/30 | 0.3841 | 65/936 = 0.0694 | 0.5 | 1138 |
| N-best LLM without context | 0/30 | 0.0000 | 54/936 = 0.0577 | 5.5 | 1343 |
| Wrong context lexical control | 0/30 | 0.0000 | 63/936 = 0.0673 | 0.0 | N/A |

Four-manifest no-phone replay uses the same 138 ASR outputs: 552 context replays, not 552 independent utterances. Project and homophone-weighted contexts each recover 6/30 terms and introduce 92 false terms; empty/unrelated context retains 0/30 and zero false terms. These mapping results describe the **recorded fusion code revision before the separate semantic-alias guard**, not a recommended default. Candidate-only LLM selection still introduces 53 false terms on project-context controls; no hallucinated free text does not imply no false contextual insertions.

Independent actual phones are available for a source-selected 12 negative clips: 6 dev and 6 test, no targets. Phone-only and phone-plus-LLM introduce zero false terms and retain WER 0; all phone-plus-LLM rows abstain with no admissible choices. No-phone LLM introduces 2 false terms on dev and 4 on test. This tiny, all-negative phone subset cannot establish positive recall or broad false-alarm safety.

## Actual PyTorch Whisper trie execution

Optional `openai-whisper==20250625` executed with shared `torch==2.11.0+cu128`, CPU only, two threads, `D:/models/tiny.en.pt`, beam size 5. The checkpoint is 75,571,315 bytes, SHA-256 `d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03`, verified against the [official Whisper checkpoint manifest](https://github.com/openai/whisper/blob/main/whisper/__init__.py). All strengths use the same resident checkpoint/backend. CT2 int8 results above are a different backend and its scores are not treated as comparable PyTorch scores.

Dev strengths 0/0.5/1/2 use the same predeclared objective; strength 2 is frozen.

| Method | Terms | False terms / utterance | WER | Stage p50 ms | Recorded LLM call p50 ms |
|---|---:|---:|---:|---:|---:|
| strength_0.0 | 12/39 | 0.0000 | 65/248 = 0.2621 | 1017.3 | N/A |
| strength_0.5 | 13/39 | 0.0000 | 62/248 = 0.2500 | 1334.5 | N/A |
| strength_1.0 | 13/39 | 0.0000 | 60/248 = 0.2419 | 1317.3 | N/A |
| strength_2.0 | 13/39 | 0.0000 | 58/248 = 0.2339 | 1274.1 | N/A |

Held-out same-backend test:

| Method | Terms | False terms / utterance | WER | Stage p50 ms | Recorded LLM call p50 ms |
|---|---:|---:|---:|---:|---:|
| strength_0.0 | 0/10 | 0.1111 | 41/96 = 0.4271 | 931.3 | N/A |
| strength_2.0 | 0/10 | 0.2222 | 40/96 = 0.4167 | 1187.8 | N/A |

No-context control matches every zero-strength test output exactly. The one-word WER change (41/96 → 40/96) accompanies zero target gain and doubled false terms (1 → 2). Pre-softmax potential cancellation still does not imply unchanged normalized sequence probability. GPU trie/Qwen execution has not been scheduled or performed.

## Integration fixes and verification

Decoder-owned fixes preserve incoming accepted/suggested candidate order on abstention and malformed replies; require complete lexical alignment rather than subsequences; preserve exact offsets/quotes/whitespace with lossless rendering; reject negative/reversed/overlapping/out-of-order phone timings; require default union coverage and evidence in each replaced word. Input objects and candidate lists are copied. Accepted order is fusion-owned; the decoder never automatically accepts every ambiguous context suggestion.

Shared-environment verification: **153 decoder/app tests passed**, plus **17/17 independent review regressions passed with `--runxfail`** after rebasing onto the app owner's callable-routing fix. Scoped Ruff passes. Real CPU trie executed successfully; real recorded app replay has no API/schema failures. The app replay's old fusion revision still inserts 6 false terms on 9 pilot test clips and 4 on 6 phone-backed negative test clips; preserving accepted fusion makes the separate alias-guard integration essential.

New tag recorded spend: **$0.11805640 / $4 cap**. Only shared `llm.chat`, fixed `tag=decoder-real`, `budget_usd=4`, GPT-4.1-mini. Exact request replay is explicit and costs zero. Original tag `decoder` spend remains separate.

Installed into completed shared venv only: `openai-whisper==20250625`, `more-itertools==11.1.0`, `tiktoken==0.14.0`. No torch in fallback; no shared-file changes; no sync restart/kill, no GPU lane use, no main push. One shell launch transiently exited with Windows `0xC0000142`; retry without the shell profile succeeded. All final measured report failure lists are empty; failed/intermediate artifacts are retained.

## Artifacts

All per-row data, chat responses and large assets stay on D:. Final evidence sources:

- `D:\contextvoice-data\runs\decoder-real\pilot-phone-dev-final.json` — SHA-256 `2f7520bd9ecc853260e71a6b37cac1e45bc0b6d8505d5107bb1de65832fc0cb9`
- `D:\contextvoice-data\runs\decoder-real\pilot-phone-test-final.json` — SHA-256 `e5894cb578dc2336916814c52e9a5dc4b4e82ffdc4cff3ea25831efb3009e957`
- `D:\contextvoice-data\runs\decoder-real\controls-context-test-final.json` — SHA-256 `9ec2b990698bbcdc95d4a9024daa8c1d14ee31da1c02a37121554405763e8b49`
- `D:\contextvoice-data\runs\decoder-real\controls-phone-dev-canonical.json` — SHA-256 `763e5758188c8e1881a5892b30e314a7548b689e45e29fc8487a9fbe42df9e59`
- `D:\contextvoice-data\runs\decoder-real\controls-phone-test-canonical.json` — SHA-256 `700a539657679e392dac57130ddbafb06ccd0b0e18f60950be815234b68b360a`
- `D:\contextvoice-data\runs\decoder-real\trie-dev.json` — SHA-256 `fd29ec6dee0b33e17cdf50e6679f8c12fcf5d5ec94c2d3e39de78737bd360d8c`
- `D:\contextvoice-data\runs\decoder-real\trie-test.json` — SHA-256 `4190303f4dae66383b9286edb8f0e8b95be14234c4ed01f56769b574b2e20d12`
- `D:\contextvoice-data\runs\decoder-real\controls-four-contexts-test.json` — SHA-256 `1f9c097093f4462d028a509a1a87905cdd488768ff4c42e9f7f9987aa52cbc63`
- `D:\contextvoice-data\runs\decoder-real\app-pilot-test.json` — SHA-256 `40b77882b6ac70b26176afd507e1af7078a66afd1c340b9a5206f63468a40b2c`
- `D:\contextvoice-data\runs\decoder-real\app-controls-test.json` — SHA-256 `7b0f608c771bd24613fab34fe695d2f522a28be12d3f2fe31088e7e686416665`

Frozen policies: `phone-frozen-canonical.json`, `trie-frozen.json`. Final phone reports include actual source-code SHA-256 values. Cached ASR inputs: `pilot-nbest.jsonl` (30 rows), `controls-nbest.jsonl` (250). Chat cache: `chat-cache/`. Run commands are in `docs/DECODER.md`. `scripts/decoder_report.py` regenerates this report from those artifacts.
