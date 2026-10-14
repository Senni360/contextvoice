"""Dutch-accent and code-switch keys for a sound-alike lexicon.

``accent_variants`` turns a spoken English form into the strings an English ASR
writes for a Dutch accent, plus the Dutch spellings a Dutch ASR writes when an
English tech term sits inside a Dutch sentence. ``accent_index_keys`` is the
same list with real Dutch words removed, so those words are not reverse-mapped
onto tech terms. ``normalize_dutch_inflection`` returns the English stem of an
allowlisted dev verb (``gecommit`` → ``commit``) and ``None`` for a bare stem
or a real Dutch word.

Plug-in for ``w/s3-c-spoken`` (``spoken_forms`` / ``SoundAlikeIndex``)::

    from contextvoice.lexicon.dutch_accent import expand_for_sound_index
    from contextvoice.lexicon.spoken import spoken_forms

    forms = expand_for_sound_index(spoken_forms(term))[:max_forms]

Use the same wrapper in ``sound_distance`` before comparing heard text with the
proposed term. A corrector should call ``normalize_dutch_inflection`` and match
that stem instead of rewriting ``gepusht`` into English ``pushed``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

_MAX_VARIANTS = 48
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")
_PUNCT = ".,!?;:\"'`()[]{}"
_VOWELS = "aeiou"


def _rules_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "lexicon" / "dutch_accent_rules.json"


@lru_cache(maxsize=1)
def _rules() -> dict[str, Any]:
    path = _rules_path()
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"accent rules must be an object: {path}")
    return data


def _keys(text: str) -> tuple[str, ...]:
    folded = re.sub(r"\s+", " ", text.casefold()).strip()
    spaced = re.sub(r"[^a-z0-9]+", " ", folded).strip()
    compact = re.sub(r"[^a-z0-9]+", "", folded)
    out: list[str] = []
    for item in (folded, spaced, compact):
        if item and item not in out:
            out.append(item)
    return tuple(out)


@lru_cache(maxsize=1)
def _blocklist() -> frozenset[str]:
    raw = _rules().get("index_blocklist") or []
    return frozenset(str(item).casefold() for item in raw)


@lru_cache(maxsize=1)
def _term_index() -> dict[str, tuple[str, ...]]:
    rules = _rules()
    buckets: dict[str, list[str]] = {}

    def add(key: str, variants: list[str]) -> None:
        for lookup in _keys(key):
            bucket = buckets.setdefault(lookup, [])
            seen = {item.casefold() for item in bucket}
            for variant in variants:
                text = str(variant).strip()
                if text and text.casefold() not in seen:
                    seen.add(text.casefold())
                    bucket.append(text)

    terms = rules.get("terms") or {}
    for key, variants in terms.items():
        add(str(key), [str(item) for item in variants])
    aliases = rules.get("aliases") or {}
    for alias, target in aliases.items():
        add(str(alias), list(buckets.get(str(target).casefold(), [])))
        for lookup in _keys(str(target)):
            if lookup in buckets:
                add(str(alias), buckets[lookup])
    return {key: tuple(value) for key, value in buckets.items()}


@lru_cache(maxsize=1)
def _verb_tables() -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    """Stem → variant forms, and inflected/Dutch form → stem."""
    blocked = _blocklist()
    by_stem: dict[str, list[str]] = {}
    to_stem: dict[str, str | None] = {}
    for verb in _rules().get("verbs") or []:
        stem = str(verb["stem"]).casefold()
        forms: list[str] = []
        for field in ("spellings", "infinitives", "participles", "other"):
            forms.extend(str(item) for item in verb.get(field) or [])
        kept: list[str] = []
        stem_compact = re.sub(r"[^a-z0-9]+", "", stem)
        for form in forms:
            folded = form.casefold().strip()
            if not folded or folded == stem:
                continue
            keys = {folded}
            compact = re.sub(r"[^a-z0-9]+", "", folded)
            if compact and compact != folded:
                keys.add(compact)
            if any(key in blocked or key in {stem, stem_compact} for key in keys):
                continue
            for key in keys:
                previous = to_stem.get(key)
                if previous is None and key in to_stem:
                    continue
                if previous is not None and previous != stem:
                    to_stem[key] = None
                    continue
                to_stem[key] = stem
            if folded not in {item.casefold() for item in kept}:
                kept.append(form.strip())
        by_stem[stem] = kept
    clean = {key: value for key, value in to_stem.items() if value}
    return (
        {stem: tuple(forms) for stem, forms in by_stem.items()},
        clean,
    )


def _apply_op(word: str, op: dict[str, Any]) -> str:
    kind = op.get("op")
    src = str(op.get("src") or "")
    dst = str(op.get("dst") or "")
    if kind == "replace":
        return word.replace(src, dst)
    if kind == "replace_prefix":
        if word.startswith(src):
            return dst + word[len(src) :]
        return word
    if kind == "replace_suffix":
        if src and word.endswith(src) and len(word) > len(src):
            return word[: -len(src)] + dst
        return word
    if kind == "replace_c":
        return re.sub(r"c(?!h)", "k", word)
    raise ValueError(f"unknown orthography op: {kind}")


def _dutchify(word: str) -> str:
    current = word
    for op in _rules().get("dutch_orthography") or []:
        current = _apply_op(current, op)
    return current


def _vowel_variants(word: str) -> list[str]:
    out: list[str] = []
    devoice = (_rules().get("final_devoicing") or {}).get("map") or {}
    for shift in _rules().get("vowel_shifts") or []:
        op = shift.get("op")
        if op == "replace_once":
            src = str(shift.get("src") or "")
            dst = str(shift.get("dst") or "")
            if src and src in word:
                out.append(word.replace(src, dst, 1))
        elif op == "trap_a":
            vowels = [char for char in word if char in _VOWELS]
            if vowels == ["a"]:
                out.append(word.replace("a", "e", 1))
        elif op == "kit_i":
            max_len = int(shift.get("max_len") or 4)
            if (
                len(word) <= max_len
                and "th" not in word
                and re.fullmatch(r"[^aeiou]*i[^aeiou]", word)
            ):
                out.append(word.replace("i", "ie", 1))
        elif op == "magic_e":
            mapping = {str(key): str(value) for key, value in (shift.get("map") or {}).items()}
            match = re.fullmatch(r"(.*?)([aio])([^aeiou])e", word)
            if not match:
                continue
            pre, vowel, cons = match.groups()
            if vowel not in mapping:
                continue
            long = mapping[vowel]
            out.append(f"{pre}{long}{cons}")
            if cons in devoice:
                out.append(f"{pre}{long}{devoice[cons]}")
            if vowel == "o":
                out.append(f"{pre}oa{devoice.get(cons, cons)}")
    return out


def _systematic(word: str) -> list[str]:
    if len(word) < 3 or not word.isalpha():
        return []
    rules = _rules()
    out: list[str] = []
    start = 0
    replacements = (rules.get("th_stopping") or {}).get("replacements") or ["d", "t"]
    while True:
        found = word.find("th", start)
        if found < 0:
            break
        for rep in replacements:
            out.append(word[:found] + str(rep) + word[found + 2 :])
        start = found + 2

    devoice = (rules.get("final_devoicing") or {}).get("map") or {}
    before_e = (rules.get("final_devoicing") or {}).get("before_silent_e") or {}
    if word[-1] in devoice:
        out.append(word[:-1] + str(devoice[word[-1]]))
    if len(word) >= 3 and word[-1] == "e" and word[-2] in before_e:
        out.append(word[:-2] + str(before_e[word[-2]]) + "e")

    wv = rules.get("wv_confusion") or {}
    skip_prefixes = tuple(wv.get("skip_initial_prefixes") or [])
    if word[0] == "v" and wv.get("initial_v"):
        out.append(str(wv["initial_v"]) + word[1:])
    elif word[0] == "w" and wv.get("initial_w") and not word.startswith(skip_prefixes):
        out.append(str(wv["initial_w"]) + word[1:])
    if wv.get("medial"):
        vpos = word.find("v")
        if vpos > 0:
            out.append(word[:vpos] + "w" + word[vpos + 1 :])
        wpos = word.find("w")
        if wpos > 0:
            out.append(word[:wpos] + "v" + word[wpos + 1 :])

    guttural = rules.get("guttural_g") or {}
    min_len = int(guttural.get("min_length") or 3)
    skip_g = tuple(guttural.get("skip_prefixes") or [])
    if len(word) >= min_len and word.startswith("g") and not word.startswith(skip_g):
        for prefix in guttural.get("initial") or []:
            out.append(str(prefix) + word[1:])
    final_g = guttural.get("final")
    if final_g and len(word) >= min_len and word.endswith("g"):
        out.append(word[:-1] + str(final_g))

    out.extend(_vowel_variants(word))
    dutch = _dutchify(word)
    if dutch != word:
        out.append(dutch)
    return [item for item in out if item and item != word]


def _curated(text: str) -> list[str]:
    index = _term_index()
    out: list[str] = []
    seen: set[str] = set()
    for key in _keys(text):
        for variant in index.get(key, ()):
            folded = variant.casefold()
            if folded not in seen:
                seen.add(folded)
                out.append(variant)
    return out


def _verb_variants(token: str) -> list[str]:
    by_stem, to_stem = _verb_tables()
    folded = token.casefold()
    compact = re.sub(r"[^a-z0-9]+", "", folded)
    stems: list[str] = []
    if folded in by_stem:
        stems.append(folded)
    for key in (folded, compact):
        stem = to_stem.get(key)
        if stem and stem not in stems:
            stems.append(stem)
    out: list[str] = []
    for stem in stems:
        if stem != folded:
            out.append(stem)
        out.extend(by_stem.get(stem, ()))
    return out


def _token_variants(token: str) -> list[str]:
    out = [*_verb_variants(token), *_curated(token)]
    parts = [part.casefold() for part in re.split(r"[-']", token) if part]
    if len(parts) <= 1:
        out.extend(_systematic(token.casefold()))
        return out
    per = [_systematic(part) for part in parts]
    for index, alts in enumerate(per):
        for alt in alts[:3]:
            piece = parts[:index] + [alt] + parts[index + 1 :]
            out.append("-".join(piece))
    return out


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _dedupe(items: Iterable[str], *, drop: set[str]) -> list[str]:
    out: list[str] = []
    seen = set(drop)
    for item in items:
        text = _clean(item)
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def accent_variants(spoken_form: str) -> list[str]:
    """Mishearings and Dutch spellings for one spoken form.

    The input itself is not returned. Real Dutch words may appear here (``the``
    → ``de``); use :func:`accent_index_keys` before inserting reverse keys.
    Non-strings and blank input return an empty list.
    """
    if not isinstance(spoken_form, str):
        return []
    text = _clean(spoken_form)
    if not text:
        return []
    collected = _curated(text)
    tokens = _TOKEN.findall(text)
    if len(tokens) == 1:
        collected.extend(_token_variants(tokens[0]))
    elif tokens:
        per = [_token_variants(token) for token in tokens]
        for index, alts in enumerate(per):
            for alt in alts[:4]:
                piece = tokens[:index] + [alt] + tokens[index + 1 :]
                collected.append(" ".join(piece))
        collected.append(" ".join(_dutchify(token.casefold()) for token in tokens))
    return _dedupe(collected, drop={text.casefold()})[:_MAX_VARIANTS]


def _blocked_key(text: str) -> bool:
    blocked = _blocklist()
    key = text.casefold().strip()
    if key in blocked:
        return True
    parts = [part for part in re.split(r"[\s\-]+", key) if part]
    return len(parts) > 1 and all(part in blocked for part in parts)


def accent_index_keys(spoken_form: str) -> list[str]:
    """Accent variants safe to store as sound-alike keys.

    Drops function words and other real Dutch words (``de``, ``hoek``, ``nood``)
    so hearing them does not retrieve a tech term.
    """
    return [variant for variant in accent_variants(spoken_form) if not _blocked_key(variant)]


def expand_for_sound_index(forms: Iterable[str]) -> list[str]:
    """Append accent keys after each spoken form from ``spoken_forms``.

    Original forms are kept, including a form that happens to be a Dutch word.
    Only generated keys are filtered.
    """
    out: list[str] = []
    seen: set[str] = set()

    def add(form: str) -> None:
        text = _clean(form)
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            out.append(text)

    for form in forms:
        if not isinstance(form, str):
            continue
        add(form)
        for key in accent_index_keys(form):
            add(key)
    return out


def normalize_dutch_inflection(token: str) -> str | None:
    """English stem of a Dutch-inflected or Dutch-spelled dev verb.

    ``gecommit`` → ``commit``, ``puschen`` → ``push``, ``kommit`` → ``commit``.
    A bare English stem, a non-string, and any real Dutch word return ``None``
    so a corrector does not rewrite ``geven`` or ``merken`` into a tech term.
    """
    if not isinstance(token, str):
        return None
    key = token.strip().casefold().strip(_PUNCT).strip()
    if not key:
        return None
    compact = re.sub(r"[\s_-]+", "", key)
    blocked = _blocklist()
    if key in blocked or compact in blocked:
        return None
    _, to_stem = _verb_tables()
    for candidate in (key, compact):
        stem = to_stem.get(candidate)
        if stem and candidate != stem:
            return stem
    return None
