# Sprint 3 — progress draft, 2026-10-14

This report is being completed before the 23:00 CEST build stop and 23:20 final push.
Accuracy on the user's recordings is **silver agreement**, not gold. T3 sent messages are unchecked and never labels.

## Available now

Cloud ASR uses OpenRouter exclusively, through the common guarded spend ledger. No direct-provider keys or waiting adapters were added.
Raw, corrected and agent output modes are selectable in the server, desktop and web console. Personal memory consumes explicit review actions only.
Agent annotations preserve heard wording and rejected alternatives; the product must include the exported instruction to match evaluation.
Final default, complete launch commands and T3 mic fork validation will be recorded after integrated measurements.

## User's recording corpus

716 readable recordings, 5.527856 hours; date-frozen DEV 639 / TEST 77. Handy contributes 683 readable files and Spokenly 33.
Handy database has 676 matching rows; original raw and post-processed text are separate baselines, including 667 populated Handy post-processed rows.
Wispr's copied database has no usable audio/history rows; no invented Wispr accuracy result.
396 recordings have inferred strictly preceding thread context, 320 have none; all remain eligible for ASR, only context-bearing clips evaluate contextual S/T/W.
The join uses copied legacy T3 history and conservative recording-start cutoffs. Timestamp association does not verify which thread was focused; edited-history coverage is limited.
Language heuristic from unchecked app text: English 590, Dutch 62, undetermined 64; mixed speech can be missed. These are strata, not listened language gold.

## Measurement policy

Each silver reference excludes the scored engine family and upstream dependencies. One context-free vote per family; app and hinted/corrected outputs never vote.
Silver coverage and term denominators accompany results; independent exact consensus is sparse. Gold scoring waits for completed review-pack answers.
English-forced/default-English engines are excluded from Dutch/unknown term scoring and label votes; their attempts and latency remain recorded.
Real cloud calls use at most three concurrent clips; current bake-off is serial. Batch timing includes local preparation/encoding and guarded upload/HTTP return where available.
Stop latency from paced audio replay is distinct from batch upload, text-only correction, startup, composer insertion and physical microphone use.

## Results so far

| Experiment | Measured result | Scope and limitation |
|---|---|---|
| OpenRouter discovery | 72 audio IDs; 38 successful synthetic canaries, all 25 dedicated STT | Canary reachability, not real-voice accuracy or latency distributions |
| S gate, prior private61 | Sol hits 55→45/85; 2/12 diagnosed wrong events survive | Synthetic voices from prior private messages; failed ≥50-hit recall goal |
| T lexicon, public replay | Candidate availability 117→152/237 | Availability, not accepted accuracy |
| T lexicon, real prior-context corpus | Alternatives 33→170, plain changes 0 | 396 contextual clips; label-dependent accuracy pending |
| Local warm streaming | 5/5 real DEV; Stop→local text p50/p95 0.643/1.132 s | No correction/composer/physical mic; four earlier cold failures reported separately |
| Local warm English | n=2; p50/p95 0.620/0.640 s | Small DEV sample |
| Local warm Dutch/mixed | n=2; p50/p95 1.051/1.173 s | Heuristic language groups |
| W intent pilot | 84/84 calls on 14 contextual recordings, DEV6/TEST8 | No winning mode; independent silver identifier targets currently zero |
| W annotated reasoning | TEST Sol 2.495/3.985 s; Sonnet 1.933/2.510 s p50/p95 | Text reasoning only, n=8 each |
| TypeSafe/Jev | 16 synthetic calls succeed; positive corrections 0/6 vs gate 5/6 | Vendor probabilities uncalibrated; asks-only, no default promotion |

Full ASR silver TermAcc/WER, Handy baselines, new-change counts, cloud Stop latency and integrated editable-text measurements are still running.
Genuine wrong changes on the user's recordings and user-gold intent accuracy are **not measured** until review.

## Review and one-command gold scoring

Private pack: `D:\contextvoice-data\user-review\index.html`, `pack.json`, `reviews.json`, local media.
40 clips with about five provisional easy/negative controls; selection uses disagreements and term density independently of silver confidence.
Use the loopback review server so completed answers save durably; the field starts blank. Draft/empty answers are not gold.

```powershell
$env:PYTHONPATH="$PWD\src"
& D:\contextvoice-data\venv\Scripts\python.exe scripts/data_user_review.py serve
& D:\contextvoice-data\venv\Scripts\python.exe scripts/eval_user_bakeoff_gold.py
```

The offline command discovers saved outputs, keeps failed arms visible, scores completed gold before memory ingestion, and reports silver-to-gold agreement.
Transcript WER and coding-agent identifier intent are scored separately. Original apps, private transcripts/audio, keys and review answers are never committed.

## Verification, spend and next steps

Main focused verification: 125 streaming/cloud/intent/bake-off and 300 app/product tests passed. Full final integrated suite remains pending.
Starting ledger $6.954246; checkpoint sprint net $0.803 including reservations. Final settled API spend and unresolved reserves will be reported separately.
No new direct-provider credentials are needed. Existing OpenRouter and TypeSafe keys worked.

Next: finish frozen held-out ASR and Stop→editable measurements; refresh the 40-clip pack with all saved variants; use the user's completed answers for gold scoring and then assess correction memory on an earlier/later review split.
