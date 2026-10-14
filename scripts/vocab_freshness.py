"""Vocabulary freshness analysis (Sprint 3, analytics).

Question: how fast does the user's dictation vocabulary change, how often must a
personal lexicon refresh, and what does a cold start on a brand-new project get
from prior history?

Reads the read-only copies under D:\\contextvoice-data\\user-dictation\\ and uses
the same term-extraction rules as the sprint-3 vocabulary miner
(scripts/mine_user_vocab.py, branch w/s3-c-miner) so the catalog matches the
miner output. Prints aggregate JSON only; private per-week lists stay on D:.

Usage:
  $env:PYTHONPATH="$PWD\\src"
  & D:\\contextvoice-data\\venv\\Scripts\\python.exe scripts/vocab_freshness.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

DEFAULT_DATA = Path(r"D:\contextvoice-data\user-dictation")
DEFAULT_OUT = Path(r"D:\contextvoice-data\analytics\vocabfreshness")

# --- identical to scripts/mine_user_vocab.py ---------------------------------
_IDENTIFIER = re.compile(
    r"(?:"
    r"[a-z]+(?:[A-Z][a-z0-9]*)+|"
    r"[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+|"
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+|"
    r"[A-Z]{2,}[A-Z0-9]*|"
    r"[A-Za-z]*\d+[A-Za-z0-9_]*"
    r")"
)
_BACKTICK = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[A-Za-zÀ-ÿ0-9_]+(?:'[A-Za-z]+)?")

LAGS_DAYS = (1, 2, 3, 4, 5, 7, 10, 14, 21, 28)


def _ts_to_date(ts: int | float | None) -> str | None:
    if ts is None:
        return None
    t = float(ts)
    if t > 1_000_000_000_000:
        t /= 1000.0
    return datetime.fromtimestamp(t, UTC).date().isoformat()


def _tokenize(text: str) -> list[str]:
    return _WORD.findall(text or "")


def _term_kind(term: str) -> str:
    if "." in term and re.search(r"\.[A-Za-z]{1,6}$", term):
        return "file"
    if _IDENTIFIER.fullmatch(term) and any(c.isupper() for c in term):
        return "identifier"
    if term[:1].isupper():
        return "proper_noun"
    if re.search(r"[A-Za-z_][A-Za-z0-9_]*", term):
        return "jargon"
    return "other"


def extract_terms(text: str) -> set[str]:
    found: set[str] = set()
    for m in _BACKTICK.finditer(text):
        found.add(m.group(1).strip())
    for m in _IDENTIFIER.finditer(text):
        t = m.group(0)
        if len(t) >= 2 and not t.isdigit():
            found.add(t)
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text):
        found.add(m.group(1))
    return found


def handy_substitutions(raw: str, post: str) -> list[tuple[str, str]]:
    raw_t, post_t = _tokenize(raw), _tokenize(post)
    if not raw_t or not post_t:
        return []
    sm = SequenceMatcher(None, raw_t, post_t)
    pairs: list[tuple[str, str]] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op != "replace":
            continue
        heard = " ".join(raw_t[i1:i2])
        intended = " ".join(post_t[j1:j2])
        if not heard or not intended or heard.lower() == intended.lower():
            continue
        if len(heard) < 2 or len(intended) < 2:
            continue
        if _IDENTIFIER.search(intended) or intended[:1].isupper() or any(c.isupper() for c in intended):
            pairs.append((heard, intended))
    return pairs


def load_utterances(data_root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    db = data_root / "handy" / "history.db"
    if db.is_file():
        conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT id, timestamp, transcription_text, post_processed_text "
            "FROM transcription_history"
        ).fetchall()
        conn.close()
        for rid, ts, raw, post in rows:
            raw, post = raw or "", post or ""
            out.append(
                {
                    "source": "handy",
                    "date": _ts_to_date(ts),
                    "text": post if post.strip() else raw,
                    "raw": raw,
                    "post": post,
                    "uid": f"handy:{rid}",
                }
            )
    hist = data_root / "spokenly" / "History"
    if hist.is_dir():
        for path in sorted(hist.rglob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8-sig"))
            except (OSError, json.JSONDecodeError):
                continue
            d = _ts_to_date(doc.get("creation_date"))
            content = doc.get("content") or {}
            text = ((content.get("dictation") or {}).get("success") or {}).get(
                "transcription_text"
            ) or ""
            if str(text).strip():
                out.append(
                    {
                        "source": "spokenly",
                        "date": d,
                        "text": str(text),
                        "raw": "",
                        "post": "",
                        "uid": f"spokenly:{path.stem}",
                    }
                )
    return [u for u in out if u["date"]]


def _week_start(iso: str) -> str:
    d = date.fromisoformat(iso)
    return (d - timedelta(days=d.weekday())).isoformat()


def analyse(data_root: Path) -> dict[str, Any]:
    utts = load_utterances(data_root)
    utts.sort(key=lambda u: (u["date"], u["uid"]))

    # occurrences: one (date, term) per utterance per term (set extraction)
    occ: list[tuple[str, str]] = []
    first_seen: dict[str, str] = {}
    last_seen: dict[str, str] = {}
    count: Counter = Counter()
    for u in utts:
        terms = extract_terms(u["text"])
        for heard, intended in handy_substitutions(u["raw"], u["post"]):
            terms.add(intended)
        for t in terms:
            occ.append((u["date"], t))
            count[t] += 1
            first_seen.setdefault(t, u["date"])
            last_seen[t] = u["date"]

    total_terms = len(first_seen)
    total_occ = len(occ)
    kinds = {t: _term_kind(t) for t in first_seen}

    # --- weekly new terms -----------------------------------------------------
    week_new: Counter = Counter()
    week_used: dict[str, set[str]] = defaultdict(set)
    week_utts: Counter = Counter()
    week_occ: Counter = Counter()
    for u in utts:
        week_utts[_week_start(u["date"])] += 1
    for d, t in occ:
        week_used[_week_start(d)].add(t)
        week_occ[_week_start(d)] += 1
    for t, d in first_seen.items():
        week_new[_week_start(d)] += 1

    weeks = sorted(week_used)
    weekly = []
    cumulative = 0
    for w in weeks:
        cumulative += week_new[w]
        new_ident = sum(
            1
            for t, d in first_seen.items()
            if _week_start(d) == w and kinds[t] in ("identifier", "file")
        )
        weekly.append(
            {
                "week": w,
                "dictations": week_utts[w],
                "term_occurrences": week_occ[w],
                "distinct_terms_used": len(week_used[w]),
                "new_terms": week_new[w],
                "new_identifier_terms": new_ident,
                "cumulative_terms": cumulative,
            }
        )

    # mature rate: drop the first two weeks (corpus start-up is a discovery artifact)
    mature_new = [row["new_terms"] for row in weekly[2:]]
    mature_weeks = max(len(mature_new), 1)

    # power-law decay fit on weeks 2..n: new ~ a * week_index^-alpha
    xs = list(range(2, len(weekly) + 1))
    ys = [math.log(max(weekly[i - 1]["new_terms"], 1)) for i in xs]
    decay = _loglog_fit(xs, ys)

    # --- lexicon refresh cadence ---------------------------------------------
    # lexicon rebuilt every L days at bucket boundaries from the first dictation
    # day. An occurrence is a miss when its term first appeared after the last
    # rebuild before it: fresh terms can never be known until the next refresh.
    start_day = date.fromisoformat(utts[0]["date"])
    occ_days = [(date.fromisoformat(d) - start_day).days for d, _ in occ]
    first_day = {t: (date.fromisoformat(d) - start_day).days for t, d in first_seen.items()}
    utt_terms: list[list[str]] = []
    cur_uid = None
    for u in utts:
        terms = extract_terms(u["text"])
        for heard, intended in handy_substitutions(u["raw"], u["post"]):
            terms.add(intended)
        utt_terms.append(sorted(terms))

    refresh = []
    for lag in (0, *LAGS_DAYS):
        miss_occ = 0
        if lag == 0:
            # rebuild after every dictation: the floor is each term's first use
            miss_occ = total_terms
        else:
            for day, t in occ:
                fd = first_day[t]
                day_i = (date.fromisoformat(day) - start_day).days
                # rebuild at the start of each lag-day bucket; it has only
                # observed history strictly before that boundary, so a term that
                # first appears in the current bucket is not yet in the lexicon.
                if fd >= (day_i - day_i % lag):
                    miss_occ += 1
        refresh.append(
            {
                "refresh_days": lag,
                "miss_occurrence_rate": round(miss_occ / total_occ, 4),
                "miss_occurrences": miss_occ,
            }
        )

    # utterance-level miss rate (share of dictations with >=1 uncached term)
    for lag, row in zip((0, *LAGS_DAYS), refresh):
        hit = 0
        for u, terms in zip(utts, utt_terms, strict=True):
            day = (date.fromisoformat(u["date"]) - start_day).days
            if lag == 0:
                missed = any(first_day.get(t, 0) == day for t in terms)
            else:
                rebuild = day - day % lag
                missed = any(first_day.get(t, 0) >= rebuild for t in terms)
            hit += int(missed)
        row["miss_dictation_rate"] = round(hit / len(utts), 4)

    # --- cold start on a new project -----------------------------------------
    # A brand-new project starts with the personal lexicon built from all prior
    # history. Coverage of week w = share of that week's terms already seen in an
    # earlier week (no per-project labels exist, so prior history is the proxy).
    seen_so_far: set[str] = set()
    cold = []
    for w in weeks:
        terms = week_used[w]
        prior = seen_so_far & terms
        covered_distinct = len(prior) / len(terms) if terms else 0.0
        occ_w = [(d, t) for d, t in occ if _week_start(d) == w]
        covered_occ = sum(1 for _, t in occ_w if t in seen_so_far) / len(occ_w) if occ_w else 0.0
        by_kind: dict[str, float] = {}
        for kind in ("identifier", "file", "proper_noun", "jargon", "other"):
            kt = [t for t in terms if kinds[t] == kind]
            if kt:
                by_kind[kind] = round(sum(1 for t in kt if t in seen_so_far) / len(kt), 4)
        cold.append(
            {
                "week": w,
                "distinct_terms": len(terms),
                "new_terms": week_new[w],
                "cold_start_distinct_coverage": round(covered_distinct, 4),
                "cold_start_occurrence_coverage": round(covered_occ, 4),
                "coverage_by_kind": by_kind,
            }
        )
        seen_so_far |= terms

    later = [row for row in cold if row["week"] != weeks[0]]
    mean_cold_distinct = sum(r["cold_start_distinct_coverage"] for r in later) / max(len(later), 1)
    mean_cold_occ = sum(r["cold_start_occurrence_coverage"] for r in later) / max(len(later), 1)

    # aggregate cold-start coverage by kind across weeks 2..n
    kind_cold: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [covered, total]
    new_kind_weeks2 = Counter()
    seen_agg: set[str] = set(week_used[weeks[0]])
    for w in weeks[1:]:
        for t in week_used[w]:
            kind_cold[kinds[t]][1] += 1
            if t in seen_agg:
                kind_cold[kinds[t]][0] += 1
        for t, d in first_seen.items():
            if _week_start(d) == w:
                new_kind_weeks2[kinds[t]] += 1
        seen_agg |= week_used[w]
    cold_by_kind = {
        k: round(v[0] / v[1], 4) for k, v in sorted(kind_cold.items()) if v[1]
    }

    # --- recurrence / lifespan ------------------------------------------------
    lifespans = []
    for t, d in first_seen.items():
        span = (date.fromisoformat(last_seen[t]) - date.fromisoformat(d)).days
        lifespans.append(span)
    n_weeks_active = Counter()
    active_weeks: dict[str, set[str]] = defaultdict(set)
    for d, t in occ:
        active_weeks[t].add(_week_start(d))
    for t in first_seen:
        n_weeks_active[len(active_weeks[t])] += 1
    one_week = sum(c for k, c in n_weeks_active.items() if k <= 1)
    span_ok = sum(1 for s in lifespans if s >= 7)

    # --- kind composition -----------------------------------------------------
    kind_counts = Counter(kinds.values())
    kind_occ = Counter()
    for _, t in occ:
        kind_occ[kinds[t]] += 1

    # --- burstiness: activity volume, gaps, arrival vs dictation volume -------
    per_week = [(row["dictations"], row["new_terms"]) for row in weekly]
    corr = _pearson(per_week)
    days = sorted({date.fromisoformat(d) for d, _ in occ})
    gaps = [(b - a).days for a, b in zip(days, days[1:], strict=False)]
    gap_hist = Counter(gaps)
    last14 = sum(1 for t, d in first_seen.items() if (date.fromisoformat(utts[-1]["date"]) - date.fromisoformat(d)).days <= 14)

    return {
        "corpus": {
            "dictations": len(utts),
            "by_source": dict(Counter(u["source"] for u in utts)),
            "date_min": utts[0]["date"],
            "date_max": utts[-1]["date"],
            "span_days": (date.fromisoformat(utts[-1]["date"]) - start_day).days,
            "weeks_observed": len(weeks),
            "distinct_terms": total_terms,
            "term_occurrences": total_occ,
            "occurrences_per_term_mean": round(total_occ / total_terms, 2),
        },
        "weekly": weekly,
        "new_terms_summary": {
            "total_distinct": total_terms,
            "first_two_weeks_new": sum(row["new_terms"] for row in weekly[:2]),
            "mature_new_per_week_mean": round(sum(mature_new) / mature_weeks, 2),
            "mature_new_per_week_max": max(mature_new) if mature_new else 0,
            "new_terms_last_14_days": last14,
            "power_law_alpha": decay["alpha"],
            "power_law_r2": decay["r2"],
            "activity_newterms_pearson_r": corr,
            "new_terms_per_100_dictations_mean": round(
                100.0 * sum(row["new_terms"] for row in weekly) / max(sum(row["dictations"] for row in weekly), 1), 2
            ),
        },
        "dictation_day_gaps": {
            "distinct_active_days": len(days),
            "gap_days_histogram": {str(k): v for k, v in sorted(gap_hist.items())},
            "max_gap_days": max(gaps) if gaps else 0,
        },
        "refresh": refresh,
        "refresh_note": (
            "miss = term occurrence whose first appearance is after the last rebuild; "
            "lag 0 rebuilds after every dictation and is the irreducible first-appearance floor"
        ),
        "cold_start": {
            "weekly": cold,
            "mean_distinct_coverage_weeks_2_on": round(mean_cold_distinct, 4),
            "mean_occurrence_coverage_weeks_2_on": round(mean_cold_occ, 4),
            "mean_new_term_share_weeks_2_on": round(1.0 - mean_cold_distinct, 4),
            "coverage_by_kind_weeks_2_on": cold_by_kind,
            "new_terms_by_kind_weeks_2_on": dict(new_kind_weeks2),
        },
        "recurrence": {
            "terms_in_one_week_only": one_week,
            "one_week_share": round(one_week / total_terms, 4),
            "terms_spanning_ge_7_days": span_ok,
            "span_ge_7d_share": round(span_ok / total_terms, 4),
            "weeks_active_histogram": {str(k): v for k, v in sorted(n_weeks_active.items())},
        },
        "kind_composition": {
            "distinct": dict(kind_counts),
            "occurrences": dict(kind_occ),
            "identifier_like_share_distinct": round(
                (kind_counts["identifier"] + kind_counts["file"]) / total_terms, 4
            ),
            "identifier_like_share_occurrences": round(
                (kind_occ["identifier"] + kind_occ["file"]) / total_occ, 4
            ),
        },
    }


def _pearson(pairs: list[tuple[float, float]]) -> float:
    n = len(pairs)
    if n < 2:
        return 0.0
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    sxy = sum((x - mx) * (y - my) for x, y in pairs)
    return round(sxy / math.sqrt(sxx * syy), 3) if sxx and syy else 0.0


def _loglog_fit(xs: list[int], ys: list[float]) -> dict[str, float]:
    n = len(xs)
    if n < 3:
        return {"alpha": 0.0, "r2": 0.0}
    mx = sum(math.log(x) for x in xs) / n
    my = sum(ys) / n
    sxx = sum((math.log(x) - mx) ** 2 for x in xs)
    sxy = sum((math.log(x) - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    slope = sxy / sxx if sxx else 0.0
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * math.log(x))) ** 2 for x, y in zip(xs, ys, strict=True))
    r2 = 1 - ss_res / ss_tot if ss_tot else 0.0
    return {"alpha": round(-slope, 3), "r2": round(r2, 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    result = analyse(args.data_root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "vocab_freshness.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
