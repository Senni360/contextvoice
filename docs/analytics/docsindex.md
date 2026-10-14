# docsindex — documentation map and drift audit

Agent `docsindex`, branch `w/s3-an-docsindex`. Deliverable: `docs/INDEX.md`.
Offline, `$0`, no models or network; only `git ls-tree` / `git show` / `git log`.

## Question

Which documentation exists across the repo, which branch carries it, what does each
doc claim, and where do docs contradict each other or go stale?

## Method

1. `git for-each-ref refs/remotes/origin refs/heads` plus `git ls-tree -r --name-only
   <ref> docs`, filtered to `*.md`, over every ref (150 docs found; 131 on `main`).
2. For each doc, `git show <branch>:<path>` to read the newest version; the ref that
   carries it decides the status (`main` vs `branch-only <branch>`).
3. `git log --name-only` per ref to date each doc and detect which refs edited it.
4. Read digest (heading + first paragraph + metric-bearing lines), then hand-wrote a
   one-line summary and, for results docs, the headline numbers.
5. Cross-read all metric lines for the same named benchmark to find disagreements.

Scripts/data (not committed, private-side helper): `D:\contextvoice-data\analytics\docsindex\`
(`inventory.py`, `inventory.json`, `digest.txt`, `list_all.py`, `list_branchonly.py`).

## Numbers

- **150** `docs/**/*.md` total; **131 on `main`**, **19 branch-only** at first refresh
  (6 `docs/analytics/`, 12 `docs/ideas/`, 1 `docs/T3_MIC_STREAMING.md`).
- Topics: 12 product-usage, 21 results reports, 7 context/T3, 12 ASR/transport,
  13 correction/gate, 7 lexicon, 13 data, 6 latency, 6 analytics, 21 research ideas,
  38 team/process/reviews (docs are counted once; several are cross-listed).
- Stale/zero-arg docs identified: 9 whole docs plus the S1 `REVIEW_*` set.

## Findings (contradictions and drift)

1. **Gate recall 44/85 vs 45/85** — `REVIEW3.md` keeps the pre-fix 44; the safety fix
   moved `PROPOSAL_GATE3.md`/`REPORT3.md` to 45. `STATUS.md` meanwhile writes "45/55",
   a denominator typo (the cohort is 85 targets over 61 clips).
2. **Balanced TEST55 TermAcc 24/58 vs 28/58 vs 29/58** — three frozen policies
   (hybrid, acoustic-verify, context-union). Name the policy or the numbers collide.
3. **Spend** — `RUNTIME.md` ~$0.363 vs the settled $2.25649741 in
   `WORKER_CLOSURE.md`/`results/REVIEW_REPORT.md`. RUNTIME is a stale snapshot; S3 has
   its own ledger ($0.803 net at the STATUS checkpoint).
4. **Public 225/237 vs private 55/85** — different corpora; the public number carries
   memorization risk and must not be quoted as user-voice accuracy.
5. **Stale docs** — PLAN, REPORT, BRANCH_CLOSURE, WORKER_CLOSURE, RUNTIME, STATUS,
   RELEASE_CHECKLIST and the S1 reviews describe earlier states.

## What it means for the product

- The repo has no single entry point for docs; `INDEX.md` fixes that and is the place
  to see what is current vs historical before quoting a number in REPORT3.
- The recurring failure mode is **quoting a metric without its benchmark name and
  policy**, not bad measurements. The gate 44/45 and TEST55 24/28/29 cases are pure
  bookkeeping issues.
- Several S3 claims are still **unmeasured**, not contradicted: gold accuracy, real
  cloud Stop→editable p50/p95, and genuine wrong changes all await the review pack.

## Recommended next steps

1. Lead: use `docs/INDEX.md` when drafting REPORT3/STATUS and cite one number per
   benchmark-policy pair.
2. Fix `STATUS.md`'s "45/55" typo (owner: lead).
3. Mark stale docs at the top (one-line "historical; see X") rather than deleting them.
4. Keep the index refreshing: re-run the helper and re-commit while S3 docs land.

## Limits

- The map is a snapshot; `main` and branches move. Branch-only status reflects the
  refresh time, not a merge decision.
- Summaries come from headings/first paragraphs and the metric lines I read, not a
  full read of all 1449-line evidence files.
- I did not verify every number against its underlying run artifact; I only compared
  docs to each other.
