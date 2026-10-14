"""Sound-alike search over lexicon terms without G2P or native phonetics."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from time import perf_counter

from rapidfuzz.distance import Levenshtein

from ._metaphone import phrase_keys
from .spoken import spoken_forms

_WORD = re.compile(r"[a-z0-9]+")


def _compact(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def _format_only(heard: str, proposed: str) -> bool:
    if _compact(heard) != _compact(proposed):
        return False
    if heard.casefold() == proposed.casefold():
        return True
    allowed = " _\t\r\n"
    h, p = heard.rstrip(".!?, "), proposed.rstrip(".!?, ")
    structural = lambda s: "".join(c for c in s if not c.isalnum() and c not in allowed)
    if structural(h) != structural(p):
        return False
    if any(c.isdigit() for c in heard + proposed):
        return re.sub(r"\s+", " ", h).strip().casefold() == re.sub(r"\s+", " ", p).strip().casefold()
    return True


def _normalize_heard(text: str) -> tuple[str, str]:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = _WORD.findall(text)
    spaced = " ".join(words)
    glued = "".join(words)
    return spaced, glued


def _key_distance(left: str, right: str) -> float:
    if not left or not right:
        return 1.0
    if left == right:
        return 0.0
    dist = Levenshtein.distance(left, right)
    denom = max(len(left), len(right), 1)
    return min(1.0, dist / denom)


def _phonetic_keys(text: str) -> tuple[str, str]:
    spaced, glued = _normalize_heard(text)
    if not spaced and not glued:
        return "", ""
    p1, a1 = phrase_keys(spaced or glued)
    p2, a2 = phrase_keys(glued or spaced)
    return p1 + ":" + p2, a1 + ":" + a2


def _pair_distance(heard: str, candidate: str) -> float:
    h_keys = _phonetic_keys(heard)
    c_keys = _phonetic_keys(candidate)
    best = 1.0
    for hk in h_keys:
        if not hk:
            continue
        for ck in c_keys:
            if not ck:
                continue
            best = min(best, _key_distance(hk, ck))
    h_sp, h_gl = _normalize_heard(heard)
    c_sp, c_gl = _normalize_heard(candidate)
    if h_gl and c_gl:
        best = min(best, _key_distance(h_gl, c_gl) * 0.85)
    if h_sp and c_sp:
        best = min(best, Levenshtein.normalized_distance(h_sp, c_sp))
    return best


def sound_distance(heard: str, proposed: str) -> float:
    """Phonetic dissimilarity in [0, 1]; format-only edits score ~0."""
    if not isinstance(heard, str) or not isinstance(proposed, str):
        raise TypeError("heard and proposed must be strings")
    if _format_only(heard, proposed):
        return 0.0
    forms = list(dict.fromkeys([proposed, *spoken_forms(proposed)]))
    if not heard.strip():
        return 1.0
    return min(_pair_distance(heard, form) for form in forms)


@dataclass(frozen=True)
class SoundMatch:
    term: str
    spoken_form: str
    distance: float
    score: float


_MAX_BLOCK_CANDIDATES = 500
_PREFILTER_CAP = 350


class SoundAlikeIndex:
    """Inverted metaphone index for 1–4 word heard spans."""

    def __init__(self, terms: list[str], *, max_forms: int = 24) -> None:
        self._entries: list[tuple[str, str, str, str, int]] = []
        self._blocks: dict[str, list[int]] = {}
        self._by_compact: dict[str, list[int]] = {}
        for term in terms:
            if not term or not isinstance(term, str):
                continue
            forms = spoken_forms(term)[:max_forms]
            if term not in forms:
                forms = [term, *forms]
            for form in dict.fromkeys(forms):
                primary, alternate = _phonetic_keys(form)
                idx = len(self._entries)
                key_len = max(len(primary), len(alternate), 1)
                self._entries.append((term, form, primary, alternate, key_len))
                compact = _compact(form)
                if compact:
                    self._by_compact.setdefault(compact, []).append(idx)
                for key in (primary, alternate):
                    for block in _index_blocks(key):
                        self._blocks.setdefault(block, []).append(idx)

    def __len__(self) -> int:
        return len(self._entries)

    def search(self, heard: str, *, top_k: int = 5, max_words: int = 4) -> list[SoundMatch]:
        if top_k < 1:
            return []
        spaced, _ = _normalize_heard(heard)
        if not spaced:
            return []
        if len(spaced.split()) > max_words:
            return []
        heard_primary, heard_alt = _phonetic_keys(heard)
        query_len = max(len(heard_primary), len(heard_alt), 1)
        _, heard_gl = _normalize_heard(heard)
        candidates: set[int] = set()
        if heard_gl:
            candidates.update(self._by_compact.get(heard_gl, ()))
        for key in (heard_primary, heard_alt):
            for block in _index_blocks(key):
                candidates.update(self._blocks.get(block, ()))
        if len(candidates) > _MAX_BLOCK_CANDIDATES:
            candidates = _prefilter_candidates(
                candidates,
                self._entries,
                heard_primary,
                heard_alt,
                query_len,
                cap=_PREFILTER_CAP,
            )
        ranked: list[SoundMatch] = []
        for idx in candidates:
            term, form, primary, alternate, _ = self._entries[idx]
            dist = min(
                _pair_distance(heard, form),
                _key_distance(heard_primary, primary),
                _key_distance(heard_alt, alternate),
            )
            ranked.append(SoundMatch(term, form, dist, score=max(0.0, 1.0 - dist)))
        ranked.sort(key=lambda m: (m.distance, -m.score, m.term, m.spoken_form))
        out: list[SoundMatch] = []
        seen: set[str] = set()
        for match in ranked:
            if match.term in seen:
                continue
            seen.add(match.term)
            out.append(match)
            if len(out) >= top_k:
                break
        return out


def _prefilter_candidates(
    candidates: set[int],
    entries: list[tuple[str, str, str, str, int]],
    heard_primary: str,
    heard_alt: str,
    query_len: int,
    *,
    cap: int,
) -> set[int]:
    lo, hi = int(query_len * 0.45), int(query_len * 2.0) + 3
    scored: list[tuple[float, int]] = []
    for idx in candidates:
        _, _, primary, alternate, key_len = entries[idx]
        if not (lo <= key_len <= hi):
            continue
        dist = min(
            _key_distance(heard_primary, primary),
            _key_distance(heard_alt, alternate),
        )
        scored.append((dist, idx))
    scored.sort(key=lambda item: item[0])
    if len(scored) <= cap:
        return {idx for _, idx in scored}
    return {idx for _, idx in scored[:cap]}


def _index_blocks(key: str) -> tuple[str, ...]:
    blocks: set[str] = set()
    head = key.split(":", 1)[0]
    if len(head) >= 4:
        blocks.add("h:" + head[:6])
    for segment in key.split(":"):
        for part in segment.split(";"):
            for piece in part.split("|"):
                if len(piece) >= 4:
                    blocks.add(piece[:4])
                elif len(piece) == 3:
                    blocks.add(piece)
    if not blocks:
        blocks.add("__")
    return tuple(blocks)


def benchmark_index(
    terms: list[str],
    queries: list[str],
    *,
    repeats: int = 3,
) -> dict[str, float]:
    """Return build ms, mean query ms, and p95 query ms over *queries*."""
    t0 = perf_counter()
    index = SoundAlikeIndex(terms)
    build_ms = (perf_counter() - t0) * 1000
    samples: list[float] = []
    for _ in range(repeats):
        for query in queries:
            t1 = perf_counter()
            index.search(query, top_k=5)
            samples.append((perf_counter() - t1) * 1000)
    samples.sort()
    p95 = samples[int(0.95 * (len(samples) - 1))] if samples else 0.0
    mean = sum(samples) / len(samples) if samples else 0.0
    return {"terms": float(len(terms)), "entries": float(len(index)), "build_ms": build_ms,
            "mean_query_ms": mean, "p95_query_ms": p95}
