"""Mine personal vocabulary and misrecognitions from copied dictation apps (read-only).

Outputs on D: only; never commit private transcripts or term lists.
Stdout prints aggregate JSON only.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

DEFAULT_DATA = Path(r"D:\contextvoice-data\user-dictation")
DEFAULT_OUT = Path(r"D:\contextvoice-data\sprint3-c\miner")

# Documented language heuristic (per dictation, word-token basis).
_DUTCH = frozenset(
    """
    de het een en van ik je jij u hij zij we jullie ze dat dit die deze
    niet maar ook al wel geen nog even gewoon dus eigenlijk misschien waarschijnlijk
    graag nodig want daarom hier daar waar wat hoe waarom waarom omdat als dan
    ben is zijn was waren wordt word kan kunnen moet moeten zal zullen heb hebt heeft
    had hadden doe doet doen ga gaat gaan kom komt komen ff
    """.split()
)
_ENGLISH = frozenset(
    """
    the and you your this that with for should would could please want need think
    about just like really very some any all can will have has had are was were be
    been being into from than then when what how why where which who
    """.split()
)
_FILLERS = frozenset(
    "uh um uhm er eh like basically literally actually okay ok hmm hm".split()
    + "gewoon even dus eigenlijk ff ja nee".split()
)

_IDENTIFIER = re.compile(
    r"(?:"
    r"[a-z]+(?:[A-Z][a-z0-9]*)+|"  # camelCase
    r"[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+|"  # PascalCase
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+|"  # file.ext
    r"[A-Z]{2,}[A-Z0-9]*|"  # ACRONYM
    r"[A-Za-z]*\d+[A-Za-z0-9_]*"  # alnum with digits
    r")"
)
_BACKTICK = re.compile(r"`([^`]+)`")
_WORD = re.compile(r"[A-Za-zÀ-ÿ0-9_]+(?:'[A-Za-z]+)?")


def _require_d(path: Path) -> None:
    if path.resolve().drive.upper() != "D:":
        raise ValueError(f"path must be on D: drive: {path}")


def _ts_to_date(ts: int | float | None) -> str | None:
    if ts is None:
        return None
    t = float(ts)
    if t > 1_000_000_000_000:
        t /= 1000.0
    return datetime.fromtimestamp(t, UTC).date().isoformat()


def _tokenize(text: str) -> list[str]:
    return _WORD.findall(text or "")


def detect_language(text: str) -> str:
    """Return en | nl | mixed | empty."""
    words = [w.lower() for w in _tokenize(text)]
    if not words:
        return "empty"
    nl = sum(1 for w in words if w in _DUTCH)
    en = sum(1 for w in words if w in _ENGLISH)
    n = len(words)
    nl_r, en_r = nl / n, en / n
    if nl_r >= 0.08 and en_r >= 0.08:
        return "mixed"
    if nl_r >= 0.06 and en_r < 0.04:
        return "nl"
    if en_r >= 0.06 and nl_r < 0.04:
        return "en"
    if nl > en and nl >= 2:
        return "nl"
    if en > nl and en >= 2:
        return "en"
    if nl and en:
        return "mixed"
    return "en" if en else ("nl" if nl else "mixed")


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


@dataclass
class Utterance:
    source: str
    text: str
    raw: str | None = None
    post: str | None = None
    date: str | None = None
    utterance_id: str = ""


@dataclass
class TermStats:
    count: int = 0
    sources: Counter = field(default_factory=Counter)
    first_seen: str | None = None
    last_seen: str | None = None
    spoken_forms: Counter = field(default_factory=Counter)

    def bump(self, source: str, date: str | None) -> None:
        self.count += 1
        self.sources[source] += 1
        if date:
            if self.first_seen is None or date < self.first_seen:
                self.first_seen = date
            if self.last_seen is None or date > self.last_seen:
                self.last_seen = date


def extract_terms(text: str) -> set[str]:
    found: set[str] = set()
    for m in _BACKTICK.finditer(text):
        found.add(m.group(1).strip())
    for m in _IDENTIFIER.finditer(text):
        t = m.group(0)
        if len(t) >= 2 and not t.isdigit():
            found.add(t)
    # Capitalized multi-word product names (Claude Code, Open Router)
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b", text):
        found.add(m.group(1))
    return found


def load_handy(data_root: Path) -> list[Utterance]:
    db = data_root / "handy" / "history.db"
    if not db.is_file():
        return []
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    rows = conn.execute(
        """
        SELECT id, timestamp, transcription_text, post_processed_text
        FROM transcription_history
        """
    ).fetchall()
    conn.close()
    out: list[Utterance] = []
    for rid, ts, raw, post in rows:
        date = _ts_to_date(ts)
        post = post or ""
        raw = raw or ""
        text = post if post.strip() else raw
        out.append(
            Utterance(
                source="handy",
                text=text,
                raw=raw,
                post=post or None,
                date=date,
                utterance_id=f"handy:{rid}",
            )
        )
    return out


def load_spokenly(data_root: Path) -> list[Utterance]:
    history = data_root / "spokenly" / "History"
    out: list[Utterance] = []
    if not history.is_dir():
        return out
    for path in sorted(history.rglob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        date = _ts_to_date(doc.get("creation_date"))
        content = doc.get("content") or {}
        dictation = (content.get("dictation") or {}).get("success") or {}
        text = dictation.get("transcription_text") or ""
        if not str(text).strip():
            continue
        out.append(
            Utterance(
                source="spokenly",
                text=str(text),
                date=date,
                utterance_id=f"spokenly:{path.stem}",
            )
        )
    return out


def load_wispr(data_root: Path) -> list[Utterance]:
    db = data_root / "wispr" / "flow.sqlite"
    if not db.is_file():
        return []
    conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    out: list[Utterance] = []
    try:
        n = conn.execute('SELECT COUNT(*) FROM "History"').fetchone()[0]
    except sqlite3.Error:
        n = 0
    if n:
        rows = conn.execute(
            """
            SELECT transcriptEntityId, timestamp,
                   COALESCE(NULLIF(editedText,''), NULLIF(formattedText,''),
                            NULLIF(asrText,''), '')
            FROM History
            """
        ).fetchall()
        for eid, ts, text in rows:
            if not str(text).strip():
                continue
            date = None
            if isinstance(ts, str):
                try:
                    date = datetime.fromisoformat(ts.replace("Z", "+00:00")).date().isoformat()
                except ValueError:
                    date = None
            out.append(
                Utterance(
                    source="wispr",
                    text=str(text),
                    date=date,
                    utterance_id=f"wispr:{eid}",
                )
            )
    conn.close()
    return out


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
        tech = (
            _IDENTIFIER.search(intended)
            or intended[:1].isupper()
            or any(c.isupper() for c in intended)
        )
        if tech:
            pairs.append((heard, intended))
    return pairs


def spelling_variants(token_counts: Counter) -> list[dict[str, Any]]:
    """Group tokens identical when lowercased / space-stripped."""
    buckets: dict[str, Counter] = defaultdict(Counter)
    for tok, c in token_counts.items():
        if len(tok) < 4 or not re.search(r"[A-Za-z]", tok):
            continue
        key = re.sub(r"\s+", " ", tok.lower().strip())
        buckets[key][tok] += c
    out = []
    for _key, forms in buckets.items():
        if len(forms) < 2:
            continue
        canonical = forms.most_common(1)[0][0]
        for form, count in forms.items():
            if form == canonical:
                continue
            if SequenceMatcher(None, form.lower(), canonical.lower()).ratio() < 0.72:
                continue
            out.append(
                {
                    "heard_form": form,
                    "intended_term": canonical,
                    "count": count,
                    "kind": "spelling_variant",
                }
            )
    out.sort(key=lambda x: (-x["count"], x["heard_form"]))
    return out


def build_context_terms(term_map: dict[str, TermStats]) -> list[dict[str, Any]]:
    terms: list[dict[str, Any]] = []
    max_count = max((s.count for s in term_map.values()), default=1)
    for text, stats in sorted(term_map.items(), key=lambda x: (-x[1].count, x[0])):
        forms = [f for f, _ in stats.spoken_forms.most_common(8) if f and f != text]
        weight = round(1.0 + 4.0 * math.log1p(stats.count) / math.log1p(max_count), 3)
        src_bits = "+".join(sorted(stats.sources))
        terms.append(
            {
                "text": text,
                "spoken_forms": forms,
                "weight": weight,
                "kind": _term_kind(text),
                "source": f"user-dictation:{src_bits}",
            }
        )
    return terms


def run(data_root: Path, out_dir: Path) -> dict[str, Any]:
    _require_d(data_root)
    _require_d(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    utterances = load_handy(data_root) + load_spokenly(data_root) + load_wispr(data_root)
    term_map: dict[str, TermStats] = {}
    token_counter: Counter = Counter()
    sub_pairs: Counter = Counter()
    sub_examples: dict[tuple[str, str], list[str]] = defaultdict(list)
    lang_counts: Counter = Counter()
    word_lengths: list[int] = []
    filler_hits = 0
    total_words = 0
    identifier_tokens = 0

    for u in utterances:
        lang = detect_language(u.text)
        lang_counts[lang] += 1
        words = _tokenize(u.text)
        word_lengths.append(len(words))
        total_words += len(words)
        for w in words:
            wl = w.lower()
            token_counter[w] += 1
            if wl in _FILLERS:
                filler_hits += 1
            if _IDENTIFIER.fullmatch(w) or (w[:1].isupper() and len(w) > 2):
                identifier_tokens += 1

        for term in extract_terms(u.text):
            stats = term_map.setdefault(term, TermStats())
            stats.bump(u.source, u.date)
            term_map[term] = stats

        if u.raw and u.post:
            for heard, intended in handy_substitutions(u.raw, u.post):
                sub_pairs[(heard, intended)] += 1
                key = (heard, intended)
                if len(sub_examples[key]) < 3:
                    sub_examples[key].append(u.utterance_id)
                istats = term_map.setdefault(intended, TermStats())
                istats.spoken_forms[heard] += 1
                istats.bump("handy:post_corrected", u.date)

    variants = spelling_variants(token_counter)
    for v in variants:
        sub_pairs[(v["heard_form"], v["intended_term"])] += v["count"]

    misrecognitions = []
    for (heard, intended), count in sub_pairs.most_common():
        misrecognitions.append(
            {
                "heard_form": heard,
                "intended_term": intended,
                "count": count,
                "example_utterance_ids": sub_examples.get((heard, intended), [])[:3],
            }
        )

    word_lengths.sort()
    p50 = word_lengths[len(word_lengths) // 2] if word_lengths else 0
    p95 = word_lengths[int(len(word_lengths) * 0.95)] if word_lengths else 0

    stats = {
        "dictation_count": len(utterances),
        "by_source": dict(Counter(u.source for u in utterances)),
        "language": {
            "heuristic": (
                "Count Dutch/English function-word hits per utterance; "
                "≥8% both → mixed; ≥6% one side with <4% other → that language; "
                "else tie-break on counts; empty text → empty."
            ),
            "counts": dict(lang_counts),
        },
        "style": {
            "words_total": total_words,
            "utterance_words_p50": p50,
            "utterance_words_p95": p95,
            "filler_rate": round(filler_hits / total_words, 4) if total_words else 0.0,
            "identifier_like_token_rate": round(identifier_tokens / total_words, 4)
            if total_words
            else 0.0,
        },
        "vocabulary_term_count": len(term_map),
        "misrecognition_pair_count": len(misrecognitions),
        "handy_raw_post_pairs": sum(sub_pairs.values()),
    }

    context = {
        "summary": (
            "Personal dictation vocabulary mined from Handy, Spokenly and Wispr copies "
            f"({stats['dictation_count']} utterances)."
        ),
        "snippets": [],
        "terms": build_context_terms(term_map),
    }

    meta_path = out_dir / "user_vocab.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "terms": {
                    t: {
                        "count": s.count,
                        "sources": dict(s.sources),
                        "first_seen": s.first_seen,
                        "last_seen": s.last_seen,
                        "spoken_forms": dict(s.spoken_forms),
                    }
                    for t, s in term_map.items()
                }
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "user_vocab.context.json").write_text(
        json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "misrecognitions.json").write_text(
        json.dumps(misrecognitions, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    try:
        stats = run(args.data_root, args.output)
        print(json.dumps(stats))
        return 0
    except Exception as error:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
