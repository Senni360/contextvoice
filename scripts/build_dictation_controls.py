"""Build the false-insertion stress set at ``data/controls/dictation_controls.jsonl``.

Text only: no audio, no model calls, no external data. The content lives in
``scripts/dictation_controls_data.py`` (hand authored for this corpus).

Each row is ``{"id", "text", "kind", "traps", "terms"}`` where a trap is
``{"span", "must_stay", "tempting"}``: the span must survive a corrector
unchanged, ``must_stay`` is the required literal form, and ``tempting`` is the
wrong tech form an over-eager LLM tends to insert.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from dictation_controls_data import (
    CORRECT_TERM,
    DUTCH,
    MIXED,
    NEAR_MISS,
    PLAIN_CLOSERS,
    PLAIN_CORES,
    PLAIN_CORRECTIONS,
    PLAIN_OPENERS,
)

DEFAULT_OUT = Path("data/controls/dictation_controls.jsonl")
SEED = 20261014
MIN_WORDS = 8
MAX_WORDS = 60
TARGETS = {"plain": 150, "near-miss": 150, "correct-term": 150, "mixed": 150, "dutch-mixed": 68}

WORD_RE = re.compile(r"[A-Za-z0-9_']+")

# Unambiguous brand/identifier tokens a "plain" item must not contain.
BRAND_TOKENS = {
    "react",
    "rust",
    "swift",
    "flask",
    "docker",
    "node",
    "next",
    "cursor",
    "claud",
    "claude",
    "gem",
    "spark",
    "vue",
    "angular",
    "flutter",
    "dart",
    "svelte",
    "ruby",
    "perl",
    "sol",
    "ros",
    "mongoose",
    "express",
    "jest",
    "mocha",
    "zod",
    "redis",
    "kafka",
    "clickhouse",
    "postgres",
    "prisma",
    "zustand",
    "tailwind",
    "graphql",
    "webpack",
    "eslint",
    "prettier",
    "kubernetes",
    "terraform",
    "playwright",
    "cypress",
    "vitest",
    "celery",
    "grpc",
    "trpc",
    "openapi",
    "swagger",
    "auth0",
    "oauth",
    "jwt",
    "sqlalchemy",
    "alembic",
    "fastapi",
    "mypy",
    "ruff",
    "vercel",
    "cloudflare",
    "elasticsearch",
    "mongodb",
    "typescript",
    "usestate",
    "useeffect",
    "authprovider",
}


def tokens(text: str) -> list[str]:
    return WORD_RE.findall(text)


def find_span_ranges(text_tokens: list[str], span_tokens: list[str]) -> list[list[int]]:
    """Return every token index range where ``span_tokens`` occurs in ``text_tokens``."""
    hits = []
    n = len(span_tokens)
    for i in range(len(text_tokens) - n + 1):
        if text_tokens[i : i + n] == span_tokens:
            hits.append(list(range(i, i + n)))
    return hits


def build_plain(rng: random.Random, count: int) -> list[dict]:
    seen: dict[str, None] = {}
    attempts = 0
    while len(seen) < count and attempts < count * 200:
        attempts += 1
        text = rng.choice(PLAIN_OPENERS) + " " + rng.choice(PLAIN_CORES)
        text += rng.choice(PLAIN_CORRECTIONS)
        closer = rng.choice(PLAIN_CLOSERS)
        if closer:
            text += ", " + closer
        text = re.sub(r"\s+", " ", text).strip()
        if text in seen:
            continue
        seen[text] = None
    items = [{"id": "", "text": t, "kind": "plain", "traps": [], "terms": []} for t in seen]
    return items


def build_from_table(table, kind: str) -> list[dict]:
    items = []
    for row in table:
        text = row[0]
        terms = list(row[1])
        trap_rows = row[2] if len(row) > 2 else ()
        traps = [{"span": s, "must_stay": s, "tempting": t} for s, t in trap_rows]
        items.append({"id": "", "text": text, "kind": kind, "traps": traps, "terms": terms})
    return items


def build_near_miss(table, kind: str) -> list[dict]:
    items = []
    for text, traps in table:
        items.append(
            {
                "id": "",
                "text": text,
                "kind": kind,
                "traps": [{"span": s, "must_stay": s, "tempting": t} for s, t in traps],
                "terms": [],
            }
        )
    return items


def validate(items: list[dict]) -> None:
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids")
    if len(items) < 600:
        raise ValueError(f"need at least 600 items, got {len(items)}")
    correct_tokens = set()
    for row in CORRECT_TERM:
        for term in row[1]:
            correct_tokens.update(w.lower() for w in tokens(term))
    _ = correct_tokens  # kept for callers/debugging
    for it in items:
        text = it["text"]
        words = tokens(text)
        if not (MIN_WORDS <= len(words) <= MAX_WORDS):
            raise ValueError(f"{it['id']}: word count {len(words)} outside {MIN_WORDS}-{MAX_WORDS}")
        if it["kind"] not in TARGETS:
            raise ValueError(f"{it['id']}: bad kind {it['kind']!r}")
        if it["kind"] == "plain" and (it["traps"] or it["terms"]):
            raise ValueError(f"{it['id']}: plain item carries traps or terms")
        if it["kind"] == "plain":
            bad = {w.lower() for w in words} & BRAND_TOKENS
            if bad:
                raise ValueError(f"{it['id']}: plain item contains tech token(s) {sorted(bad)}")
        used: list[int] = []
        for trap in it["traps"]:
            if trap["must_stay"] != trap["span"]:
                raise ValueError(f"{it['id']}: must_stay != span for {trap['span']!r}")
            if trap["tempting"] == trap["span"]:
                raise ValueError(f"{it['id']}: tempting equals span for {trap['span']!r}")
            rng_tokens = find_span_ranges(words, tokens(trap["span"]))
            if len(rng_tokens) != 1:
                raise ValueError(
                    f"{it['id']}: trap {trap['span']!r} occurs {len(rng_tokens)} times"
                )
            rng_tokens = rng_tokens[0]
            if set(rng_tokens) & set(used):
                raise ValueError(f"{it['id']}: overlapping traps near {trap['span']!r}")
            used.extend(rng_tokens)
        term_ranges = []
        for term in it["terms"]:
            if term not in text:
                raise ValueError(f"{it['id']}: term {term!r} not a substring of the text")
            found = find_span_ranges(words, tokens(term))
            if not found:
                raise ValueError(f"{it['id']}: term {term!r} not found as tokens")
            for r in found:
                term_ranges.extend(r)
        if set(term_ranges) & set(used):
            raise ValueError(f"{it['id']}: a trap overlaps a correct term")


def sample(table, count: int, rng: random.Random):
    rows = list(table)
    rng.shuffle(rows)
    if count >= len(rows):
        return rows
    # Even spread keeps theme variety instead of a contiguous cut.
    step = len(rows) / count
    return [rows[int(i * step)] for i in range(count)]


EN_TAILS = (
    "and that is the whole thing",
    "just so you know",
    "nothing urgent on it",
    "when you get a moment",
    "that is all I needed",
    "no rush on it",
    "if that makes sense",
    "cheers for that one",
    "thanks in advance",
    "flag it if that looks off",
    "and that should be enough",
    "whenever you have a second",
    "just let me know",
    "and that is it for now",
    "have a quick look please",
    "so yeah that is it",
)
DEV_TAILS = (
    "can you take a look when you have a second",
    "just fix it when you get a moment",
    "no need to overthink this one",
    "that is the main thing to check",
    "flag it if you disagree with me",
    "and please keep the change small",
    "then we can ship it after review",
    "that is all for this one",
    "do not merge it yet though",
    "and add a quick check for it",
    "let me know what you find",
    "when you have a minute really",
)
NL_TAILS = (
    "kun je dat even doen",
    "laat maar weten wat je vindt",
    "geen haast mee",
    "alvast bedankt daarvoor",
    "dat is alles voor nu",
    "kijk er even naar",
    "en dan is het klaar",
    "als dat lukt tenminste",
)

TAILS_BY_KIND = {
    "plain": EN_TAILS,
    "near-miss": EN_TAILS,
    "correct-term": DEV_TAILS,
    "mixed": DEV_TAILS,
    "dutch-mixed": NL_TAILS,
}


def pad_short_items(items: list[dict], rng: random.Random) -> list[dict]:
    """Spoken dictation is not tidy; a short item gets one natural trailing clause
    so every row satisfies the 8-60 word bound. Tails are filtered against every
    trap, tempting form and correct term so they cannot create a second span hit."""
    forbidden = set(BRAND_TOKENS)
    for it in items:
        for trap in it["traps"]:
            forbidden.update(w.lower() for w in tokens(trap["span"]))
            forbidden.update(w.lower() for w in tokens(trap["tempting"]))
        for term in it["terms"]:
            forbidden.update(w.lower() for w in tokens(term))
    counters: dict[str, int] = {}
    for it in items:
        if len(tokens(it["text"])) >= MIN_WORDS:
            continue
        options = [
            t for t in TAILS_BY_KIND[it["kind"]] if not ({w.lower() for w in tokens(t)} & forbidden)
        ]
        if not options:
            raise ValueError(f"{it['text']!r}: no safe tail available")
        # Least-used tail first, tie-broken deterministically.
        options.sort(key=lambda t: (counters.get(t, 0), rng.random()))
        tail = options[0]
        counters[tail] = counters.get(tail, 0) + 1
        it["text"] = f"{it['text']}, {tail}"
    return items


def build() -> list[dict]:
    rng = random.Random(SEED)
    items: list[dict] = []
    items += build_plain(rng, TARGETS["plain"])
    items += build_near_miss(sample(NEAR_MISS, TARGETS["near-miss"], rng), "near-miss")
    items += build_from_table(sample(CORRECT_TERM, TARGETS["correct-term"], rng), "correct-term")
    items += build_from_table(sample(MIXED, TARGETS["mixed"], rng), "mixed")
    items += build_from_table(DUTCH, "dutch-mixed")
    items = pad_short_items(items, rng)
    seen_texts: set[str] = set()
    unique: list[dict] = []
    for it in items:
        if it["text"] in seen_texts:
            continue
        seen_texts.add(it["text"])
        unique.append(it)
    items = unique
    rng.shuffle(items)
    for i, it in enumerate(items, start=1):
        it["id"] = f"dc-{i:04d}"
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    items = build()
    validate(items)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps({k: it[k] for k in ("id", "text", "kind", "traps", "terms")}, ensure_ascii=False)
        for it in items
    ]
    payload = "\n".join(lines) + "\n"
    args.out.write_text(payload, encoding="utf-8", newline="\n")
    kinds: dict[str, int] = {}
    for it in items:
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    print(
        json.dumps(
            {
                "path": str(args.out),
                "items": len(items),
                "kinds": kinds,
                "trap_spans": sum(len(it["traps"]) for it in items),
                "terms": sum(len(it["terms"]) for it in items),
                "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
