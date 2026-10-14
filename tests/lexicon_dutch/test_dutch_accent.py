"""Dutch-accent keys and code-switched verb stems.

Cases are realistic dictation mishearings. Real Dutch words must not come back
as tech stems, and must not be stored as reverse index keys.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import pytest

from contextvoice.lexicon.dutch_accent import (
    accent_index_keys,
    accent_variants,
    expand_for_sound_index,
    normalize_dutch_inflection,
)

_RULES = (
    Path(__file__).resolve().parents[2] / "data" / "lexicon" / "dutch_accent_rules.json"
)

# spoken form, a variant that must be produced (case-insensitive)
VARIANTS = [
    ("the", "de"),
    ("thread", "tread"),
    ("thread", "dread"),
    ("node", "note"),
    ("load", "loat"),
    ("view", "wiew"),
    ("vite", "wide"),
    ("vite", "wite"),
    ("commit", "kommit"),
    ("commit", "committen"),
    ("commit", "gecommit"),
    ("push", "puschen"),
    ("push", "poesj"),
    ("push", "gepusht"),
    ("deploy", "deployen"),
    ("deploy", "gedeployed"),
    ("pull", "pullen"),
    ("merge", "mergen"),
    ("fix", "fixen"),
    ("fix", "fiks"),
    ("refactor", "refactoren"),
    ("refactor", "gerefactord"),
    ("use state", "useState-hook"),
    ("useState", "joesteet"),
    ("git", "chit"),
    ("git", "giet"),
    ("log", "loch"),
    ("bug", "buk"),
    ("code", "coat"),
    ("build", "built"),
    ("this", "dis"),
    ("path", "pat"),
    ("branch", "brench"),
    ("branch", "bransj"),
    ("schema", "skema"),
    ("query", "kwerie"),
    ("cache", "kesj"),
    ("cache", "kasje"),
    ("loop", "loep"),
    ("state", "steet"),
    ("server", "serwer"),
    ("config", "konfig"),
    ("three", "tree"),
    ("method", "metod"),
    ("github", "chithub"),
    ("webpack", "vebpack"),
    ("see", "sie"),
    ("ship", "sjip"),
    ("queue", "kjoe"),
    ("request", "rekwest"),
    ("pull request", "pull rekwest"),
    ("null", "nul"),
    ("that", "dat"),
    ("async", "esink"),
    ("await", "eweet"),
    ("hook", "hoek"),
    ("node", "nood"),
    ("load", "lood"),
]

# token, stem or None when a corrector must leave it alone
STEMS = [
    ("gecommit", "commit"),
    ("gepusht", "push"),
    ("gedeployed", "deploy"),
    ("refactoren", "refactor"),
    ("puschen", "push"),
    ("deployen", "deploy"),
    ("pullen", "pull"),
    ("mergen", "merge"),
    ("fixen", "fix"),
    ("committen", "commit"),
    ("kommit", "commit"),
    ("kommitten", "commit"),
    ("gepullt", "pull"),
    ("gefixt", "fix"),
    ("gerefactord", "refactor"),
    ("gepushed", "push"),
    ("fiks", "fix"),
    ("poesj", "push"),
    ("Gecommit", "commit"),
    ("deployen.", "deploy"),
    ("ge-commit", "commit"),
    ("diplooi", "deploy"),
    ("pushen", "push"),
    ("cherry-picken", "cherry-pick"),
    ("rebasen", "rebase"),
    ("stashen", "stash"),
    ("fetchen", "fetch"),
    ("forken", "fork"),
    ("debuggen", "debug"),
    ("commit", None),
    ("push", None),
    ("the", None),
    ("geven", None),
    ("werken", None),
    ("merken", None),
    ("komen", None),
    ("maken", None),
    ("kijken", None),
    ("denken", None),
    ("zeggen", None),
    ("lopen", None),
    ("kopen", None),
    ("noten", None),
    ("nood", None),
    ("gedaan", None),
    ("geweest", None),
    ("gezien", None),
    ("gewoon", None),
    ("woord", None),
    ("hoofd", None),
    ("boeken", None),
    ("gebruiken", None),
    ("bestand", None),
    ("programma", None),
    ("functie", None),
    ("waarde", None),
    ("goed", None),
    ("de", None),
    ("het", None),
    ("een", None),
    ("van", None),
    ("hoek", None),
    ("lood", None),
    ("noot", None),
    ("map", None),
    ("venster", None),
    ("schrijven", None),
    ("proberen", None),
    ("weten", None),
    ("vragen", None),
    ("vinden", None),
    ("klonen", None),
    ("branche", None),
    ("giet", None),
    ("gieten", None),
    ("toetsenbord", None),
    ("", None),
]

# spoken form, Dutch word that may be a variant but must not be an index key
INDEX_DROPS = [
    ("the", "de"),
    ("the", "te"),
    ("hook", "hoek"),
    ("node", "nood"),
    ("node", "noot"),
    ("load", "lood"),
    ("null", "nul"),
    ("path", "pad"),
    ("that", "dat"),
    ("git", "giet"),
    ("cache", "kasje"),
]

DUTCH_WORDS = [
    "geven",
    "werken",
    "merken",
    "komen",
    "maken",
    "kijken",
    "denken",
    "zeggen",
    "noten",
    "nood",
    "gedaan",
    "woord",
    "hoofd",
    "boek",
    "programma",
    "functie",
    "waarde",
    "goed",
    "de",
    "het",
    "hoek",
    "lood",
    "map",
    "venster",
    "klonen",
    "branche",
    "gieten",
    "bestand",
    "schrijven",
    "proberen",
]

TECH_TERMS = {
    "commit",
    "push",
    "pull",
    "merge",
    "deploy",
    "fix",
    "refactor",
    "node",
    "load",
    "thread",
    "vite",
    "view",
    "hook",
    "git",
    "code",
    "cache",
    "the",
    "usestate",
    "build",
    "schema",
    "query",
    "rebase",
    "stash",
    "fetch",
    "fork",
    "debug",
}


def _folded(values: list[str]) -> set[str]:
    return {value.casefold() for value in values}


@pytest.mark.parametrize(("spoken", "expected"), VARIANTS)
def test_accent_variant(spoken: str, expected: str) -> None:
    assert expected.casefold() in _folded(accent_variants(spoken))


@pytest.mark.parametrize(("token", "stem"), STEMS)
def test_normalize_dutch_inflection(token: str, stem: str | None) -> None:
    assert normalize_dutch_inflection(token) == stem


@pytest.mark.parametrize(("spoken", "blocked"), INDEX_DROPS)
def test_index_keys_drop_real_dutch_words(spoken: str, blocked: str) -> None:
    assert blocked.casefold() in _folded(accent_variants(spoken))
    assert blocked.casefold() not in _folded(accent_index_keys(spoken))


@pytest.mark.parametrize("word", DUTCH_WORDS)
def test_dutch_words_are_not_mapped_to_tech_terms(word: str) -> None:
    assert normalize_dutch_inflection(word) is None
    assert _folded(accent_variants(word)).isdisjoint(TECH_TERMS)
    assert _folded(accent_index_keys(word)).isdisjoint(TECH_TERMS)


def test_case_inventory_covers_at_least_60() -> None:
    assert len(VARIANTS) + len(STEMS) + len(INDEX_DROPS) + len(DUTCH_WORDS) >= 60


def test_rules_model_each_phenomenon() -> None:
    data = json.loads(_RULES.read_text(encoding="utf-8"))
    phenomena = set(data["phenomena"])
    expected = {
        "th_stopping",
        "final_devoicing",
        "wv_confusion",
        "guttural_g",
        "short_vowel_shift",
        "long_vowel_shift",
        "dutch_orthography",
        "dutch_asr_respelling",
        "dutch_verb_inflection",
        "code_switch_compounds",
    }
    assert expected <= phenomena
    assert data["verbs"]
    assert data["index_blocklist"]


def test_blocklist_words_do_not_normalize() -> None:
    data = json.loads(_RULES.read_text(encoding="utf-8"))
    for word in data["index_blocklist"]:
        assert normalize_dutch_inflection(word) is None


def test_expand_for_sound_index_plugs_into_spoken_forms() -> None:
    spoken = ["commit", "thread", "the", "use state"]
    expanded = [item.casefold() for item in expand_for_sound_index(spoken)]
    assert expanded[0] == "commit"
    assert "kommit" in expanded
    assert "tread" in expanded
    assert "usestate-hook" in expanded
    assert "de" not in expanded
    assert "het" not in expanded
    for earlier, later in itertools.pairwise(spoken):
        assert expanded.index(earlier) < expanded.index(later)


def test_blank_and_non_strings() -> None:
    assert accent_variants("") == []
    assert accent_variants("   ") == []
    assert accent_variants(None) == []  # type: ignore[arg-type]
    assert normalize_dutch_inflection(None) is None  # type: ignore[arg-type]
    assert normalize_dutch_inflection("   ") is None
    assert accent_index_keys("the") == []
