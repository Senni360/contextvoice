# How the user actually uses T3 Code (t3usage)

**Question.** What do the user's own T3 Code threads look like, so we can size the live-context
layer: how long a thread/project stays active (cache lifetime + refresh rate), how much useful term
signal prior messages carry, and how much of the stream is dictated.

**Method.** `scripts/analytics/t3_usage.py` opens the live T3 store read-only, exactly like
`contextvoice.context.t3` (URI `mode=ro`, `query_only=ON`, 50 ms busy timeout, read-only SQLite
authorizer, one short read transaction; no writes, no private copy, no WAL checkpoint). Tables:
`orchestration_v2_projection_{threads,messages}` + `projection_projects`. "Human user messages"
= `role='user' AND createdBy='user'` (excludes the ~1.9k agent/MCP-authored user-role rows, e.g.
delegated-task prompts). Terms come from the repo's shared `collect_t3_messages` extractor. Dictation
events come from read-only copies under `D:/contextvoice-data/user-dictation/` (Handy `history.db`,
Spokenly JSON). **Numbers only; no message text, titles, paths or terms are emitted anywhere.** Full
per-run detail stays in `D:/contextvoice-data/analytics/t3usage/metrics.json`.

**Snapshot:** live `statev2.sqlite`, run 2026-10-14 17:32 UTC, 2026-03-23 → 2026-10-14. Counts drift
because the store is live.

## Numbers

**Scale.** 360 threads total: 104 top-level threads, 256 subagent/delegated threads. 11 projects
(10 with human messages). 7,883 messages (2,142 user-role, 5,741 assistant); **762 human user
messages** across 50 active days.

**Threads & projects over time** (new top-level threads / human messages / distinct projects):
W19 2/7/3, W32 2/2/1, W34 12/38/3, W35 4/36/3, W36 15/124/4, W37 8/90/3, W38 21/203/3,
W39 10/52/3, W40 13/91/5, W41 15/93/3, W42 0/22/1. Before W34 the tool was barely used (W13–W19).
Peak month 2026-09: 59 new threads, 484 human messages, 6 projects.

**User message length.** Chars: p50 121, mean 437, p90 991, p99 4,423, max 13,179. Words:
p50 23, mean 76, p90 174.

**Messages per thread.** Human messages/thread: p50 3, mean 7.3, p90 23.7, max 90. All messages
(any role)/thread: p50 10.5, mean 40, p90 115, max 467.

**How fast the active thread/project changes.** Median time between consecutive human messages
6.7 min overall; 5.7 min when they stay in the same thread. 74% of consecutive human messages are in
the same thread; **88% in the same project**. Per active day: 15.2 human messages, 2.8 distinct
threads (median 2, p90 6), **1.6 distinct projects (median 1, p90 3)**, median 2 thread switches and
5.9 message "sessions". A session (same thread, gaps < 30 min) runs 10.4 min at the median (p90 42,
max 134) over 2.6 messages.

**Tech terms per thread & overlap between messages.** Distinct terms/thread: p50 8.5, mean 17,
p90 43.5. Terms per human message: p50 0, mean 0.49, p99 6.4 — **77.6% of human messages contain no
extractable term at all**. Consecutive human messages: Jaccard p50 0.0, mean 0.05, **91.9% share no
term**, only 3.0% share all. Consecutive messages of any role: p50 0.0, mean 0.10, 80.3% share no
term, 5.6% share all (assistant echoes help).

**Dictated vs typed.** Sources: Handy 676 events (2026-08-19 → 2026-10-01), Spokenly 33 events
(14 explicitly pasted into a T3 window), Wispr `History` empty (0 rows) in this copy. 612 human
messages fall inside the covered windows (150 outside). Share sent within Δ of the last dictation
event: **≤5 s 36.4%, ≤30 s 47.4%, ≤120 s 53.6%, ≤600 s 64.1%**. Within-window Δ: p50 3.4 s.
Dictation skews long: median 224 chars dictated vs 57 chars typed.

## What it means for the product

- **Context cache lifetime is minutes, not seconds.** A thread stays active ~10 min (p90 42 min) and
  the user stays in one project all day (median 1 project/day). Key the cache on `(project, thread)`
  and refresh cheaply on a few-seconds cadence; switching is rare (74% same thread, 88% same project),
  so a stale-context TTL of **30–60 s** is safe with no visible misses.
- **Dictation is bursty and fast.** ~half of T3 messages follow a dictation within 2 min and 36%
  within 5 s, so context must already be warm when the user hits Stop — prepare in the background,
  never on release (consistent with the existing T3 provider guidance).
- **Prior messages carry little *term* signal.** 92% of consecutive human messages share zero terms
  and 78% of user messages have no terms at all; per-thread inventory is small (median 8.5).
  Recent messages still give useful *prose/topic* context, but candidate generation should lean on
  assistant text, titles, touched files and the repo lexicon far more than on prior *user* messages.
- **Term-dense messages are the value case.** The p99 message has 6.4 terms; the ASR/context budget
  should focus on the minority of term-heavy sends rather than the median.

## Next steps

1. Feed the dictated/typed split into the latency budget: measure context-prep time against the 3.4 s
   median dictation→send gap.
2. Re-check the term-overlap result with the S/W intent eval (context → intended identifiers) to confirm
   prior messages help *intent* even when they don't help *terms*.
3. Widen dictation coverage (Wispr/Wispr Flow export; Handy after 2026-10-01) and re-run; re-run this
   script after any change to context selection or term extraction.

## Reproduce

```powershell
$env:PYTHONPATH = "<worktree>\src"; $env:CONTEXTVOICE_DATA = "D:\contextvoice-data"
& D:\contextvoice-data\venv\Scripts\python.exe scripts\analytics\t3_usage.py
```
