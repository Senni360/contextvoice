# Vocabulary freshness: how fast the user's terms change, refresh cadence, cold start

Owner `vocabfreshness` (analytics), branch `w/s3-an-vocabfreshness`, $0 cloud, CPU only.
Source of truth is the sprint-3 vocabulary miner output; this report only derives
aggregates (no private term lists leave D:).

## Questions
1. How many **new terms per week** does the user introduce, and does that rate decay?
2. **How often must a personal lexicon refresh** to stay useful?
3. What does a personal lexicon cover at **cold start on a brand-new project**?

## Data and method
- Corpus: read-only copies `D:\contextvoice-data\user-dictation\` (Handy `history.db`,
  Spokenly `History/*.json`; Wispr `History` is empty in the copy).
- **704 dictations, 2026-08-19 → 2026-10-14 (56 days, 8 ISO weeks).**
- Term extraction is byte-for-byte the miner's rules (`scripts/mine_user_vocab.py`, branch
  `w/s3-c-miner`): camel/Pascal identifiers, `file.ext`, ACRONYMs, alnum, backticks,
  Title-Case multiword, plus Handy raw→post correction targets.
- **Sanity check: this pipeline finds exactly the miner's 279 distinct terms**, so the
  catalog matches the miner output. 676 term occurrences, 2.42 uses/term.
- Per-utterance dates let this report reconstruct true weekly usage and first-appearance
  dates (the miner's `meta.json` only stores first/last seen).
- Run: `python scripts/vocab_freshness.py` → aggregate JSON and the private per-week
  breakdown under `D:\contextvoice-data\analytics\vocabfreshness\`.

## Finding 1 — new terms per week (raw)
| week (Mon) | dictations | distinct used | **new** | new identifiers | cumulative |
|---|---|---|---|---|---|
| 2026-08-17 | 116 | 57 | **57** | 24 | 57 |
| 2026-08-24 | 116 | 41 | **32** | 17 | 89 |
| 2026-08-31 | 159 | 86 | **60** | 29 | 149 |
| 2026-09-07 | 58 | 56 | **32** | 8 | 181 |
| 2026-09-14 | 170 | 104 | **70** | 24 | 251 |
| 2026-09-21 | 56 | 42 | **21** | 11 | 272 |
| 2026-10-05 | 2 | 2 | **1** | 1 | 273 |
| 2026-10-12 | 26 | 11 | **6** | 4 | 279 |

- The first two weeks (89 terms) are partly a *corpus start-up* artifact: those terms are
  new to the recording window, not necessarily new to the user.
- **Mature rate (weeks 3–8): 31.7 new terms/week, peak 70.** ≈ **40 new terms per 100
  dictations.**
- The rate does **not** smooth-decay. New-term arrival tracks dictation volume almost
  perfectly (**Pearson r = 0.95**); a power-law fit is weak (α≈1.9, R²=0.38). The user's
  vocabulary grows in **project bursts**, not a saturating curve. (Last 14 days add only 7
  terms, but October is a near-idle, Spokenly-only window.)

## Finding 2 — refresh cadence
Model: a lexicon rebuilt every L days. An occurrence is a *miss* when its term first
appeared after the last rebuild (a rebuild at the bucket boundary cannot know a term first
used inside the bucket). Miss is occurrence-weighted over all 676 occurrences.

| refresh | miss occurrences | miss rate | dictations with ≥1 miss |
|---|---|---|---|
| after every dictation (floor) | 279 | **41.3%** | 29.6% |
| 1 day | 326 | 48.2% | 29.6% |
| 3 days | 337 | 49.9% | 30.4% |
| **7 days (weekly)** | 382 | **56.5%** | 33.7% |
| 14 days | 445 | 65.8% | 38.1% |
| 28 days (monthly) | 554 | 82.0% | 42.6% |

- **41% of all term occurrences are first appearances** — even an instantly-updated global
  lexicon misses them. That is the floor.
- Staleness is a *second-order* cost: moving from daily to weekly adds ~8 points; weekly to
  monthly adds ~25. **Weekly refresh recovers ~85% of the refresh-rate benefit for ~15% of
  the cost.** Sub-weekly refresh is not worth it.
- Recurrence backs this up: **79% of terms appear in only one week**; just 19% span ≥7 days.
  A term is usually a one-shot.

## Finding 3 — cold start on a new project (personal lexicon only)
Proxy: coverage of week *w*'s terms by everything seen in *earlier* weeks (no per-project
labels exist in the miner, so prior personal history is the stand-in).

- A new week/project is **~61% new vocabulary** (distinct): prior personal history covers
  **39% distinct / 53% occurrence** on average (weeks 2–8).
- Split by kind (weeks 2–8): identifiers **49%** carry-over, proper nouns **27%**, jargon
  **3.7%**, files **7%**. New terms by kind: 102 proper nouns, 81 identifiers, 26 jargon,
  13 files.
- So the personal lexicon supplies roughly **half of a new project's terms** (mostly reused
  identifiers and product names); the other half — repo-specific identifiers, filenames and
  fresh jargon — must come from **project context** (repo symbols + T3 thread, workstream T).

## What it means for the product
1. **Refresh the personal vocabulary lexicon weekly** (background job, not per dictation).
   Daily buys little over weekly; monthly is clearly too stale.
2. **Do not rely on the personal lexicon for new projects.** Budget ~40% distinct coverage;
   the *project* lexicon built at dictation time is the load-bearing source for
   identifiers/files. Pre-warm it when the active (project, thread) changes.
3. **The gate / `[maybe:]` flow matters for ~30% of dictations** that contain a
   never-before-seen term: the system cannot have known it, so it should flag rather than
   force a correction.
4. Growth is bursty and tied to activity: trigger a lexicon refresh on *volume/project
   change*, not only on a timer (e.g. refresh after N new dictations or a new checkout).

## Caveats
- 8 weeks, one user, one 14-day gap; October is Spokenly-only and tiny, so the mature rate
  and any extrapolation are provisional.
- `first_seen` is day-granular; same-day repeats count as misses in the L≥1 model.
- "New" means new to the observed window; the true personal introduction date of early
  terms is unknown.
- Kind labels are surface-form heuristics (e.g. `git` vs `Git` differ), so the by-kind
  split is directional, not exact.
- Wispr contributes nothing here (empty `History` in the copy).

## Next steps
- Re-run after the next miner refresh (post-October) to test whether the ~32/week mature
  rate holds and whether `Wispr` adds signal.
- Cross-check cold-start coverage against the actual repo project-lexicon build
  (workstream T) on the same weeks: does project context close the identifier/file gap?
- Add an activity-triggered refresh policy and measure miss rate against the weekly timer.
