import random

import pytest

from contextvoice.phonetics import PhoneLexicon, phone_distance, search
from contextvoice.types import ContextBundle, Phone, PhoneSeq, Term


def test_coding_terms_rank_a_near_phonetic_match_first():
    terms = [
        Term("useState", ipa="j uː z s t eɪ t"),
        Term("useEffect", ipa="j uː z ɪ f ɛ k t"),
        Term("User", ipa="j uː z ɚ"),
        Term("update", ipa="ʌ p d eɪ t"),
    ]
    hits = search("j uː s s t eɪ t", terms, top_k=4)
    assert hits[0].text == "useState"
    assert hits[0].score > 0.95
    assert hits[0].distance == pytest.approx(phone_distance("j uː s s t eɪ t", terms[0].ipa))


def test_ranking_does_not_allow_large_context_weight_to_override_sound():
    terms = [Term("cat", ipa="k æ t"), Term("bat", ipa="b æ t", weight=1000)]
    assert search("k æ t", terms)[0].text == "cat"
    terms = [Term("A", ipa="k æ t", weight=1), Term("B", ipa="k æ t", weight=2)]
    assert [m.text for m in search("k æ t", terms)] == ["B", "A"]


def test_substring_search_preserves_original_times_and_indices():
    symbols = ["ɹ", "ɪ", "n", "eɪ", "m", "j", "uː", "z", "s", "t", "eɪ", "t", "n", "aʊ"]
    seq = PhoneSeq([Phone(p, i / 10, (i + 1) / 10) for i, p in enumerate(symbols)])
    hit = search(seq, [Term("useState", ipa="j uː z s t eɪ t")], substring=True)[0]
    assert (hit.phone_start, hit.phone_end) == (5, 12)
    assert (hit.start, hit.end) == (0.5, 1.2)
    assert hit.distance == 0


def test_model_compound_token_maps_to_original_phone_index():
    seq = PhoneSeq([Phone("ɑːɹ", 1, 1.2), Phone("p", 1.2, 1.3)])
    hit = search(seq, [Term("arp", ipa="ɑː ɹ p")])[0]
    assert (hit.phone_start, hit.phone_end, hit.start, hit.end) == (0, 2, 1, 1.3)


def test_alternate_pronunciations_and_no_term_mutation(monkeypatch):
    import importlib

    module = importlib.import_module("contextvoice.phonetics.search")
    calls = []

    def fake_g2p(text, language):
        calls.append(text)
        return {"primary": "p æ t", "alternate": "b æ t"}[text]

    monkeypatch.setattr(module, "g2p", fake_g2p)
    term = Term("Pat", spoken_forms=["primary", "alternate"], ipa="p æ t")
    lexicon = PhoneLexicon(ContextBundle([term]))
    assert calls == ["alternate"]
    assert lexicon.pronunciation_count == 2
    assert lexicon.search("b æ t")[0].distance == 0
    assert term.ipa == "p æ t"
    assert calls == ["alternate"]


def test_trie_matches_exhaustive_distance_with_safe_pruning():
    rng = random.Random(42)
    alphabet = ["p", "b", "t", "k", "i", "ɪ", "ɑ", "s"]
    terms = [
        Term(str(i), ipa=" ".join(rng.choices(alphabet, k=rng.randint(2, 10)))) for i in range(150)
    ]
    lexicon = PhoneLexicon(terms)
    for _ in range(15):
        query = rng.choices(alphabet, k=rng.randint(2, 10))
        threshold = rng.choice([0.2, 0.45, 0.7, 1])
        expected = sorted(
            [
                (phone_distance(query, t.ipa), t.text)
                for t in terms
                if phone_distance(query, t.ipa) <= threshold
            ]
        )[:8]
        actual = lexicon.search(query, top_k=8, max_distance=threshold)
        assert [(m.distance, m.text) for m in actual] == expected


def test_empty_threshold_and_invalid_options():
    terms = [Term("cat", ipa="k æ t")]
    assert search("", terms) == []
    assert search("s", terms, max_distance=0) == []
    assert search("k æ t", terms, top_k=0) == []
    assert search("k æ t", []) == []
    for threshold in [-1, 2, float("nan")]:
        with pytest.raises(ValueError):
            search("k", terms, max_distance=threshold)


def test_substring_search_against_exhaustive_nonempty_spans():
    rng = random.Random(109)
    alphabet = ["p", "b", "t", "k", "i", "ɪ", "ɑ", "s"]
    terms = [
        Term(str(i), ipa=" ".join(rng.choices(alphabet, k=rng.randint(2, 6)))) for i in range(20)
    ]
    lexicon = PhoneLexicon(terms)
    for _ in range(8):
        query = rng.choices(alphabet, k=rng.randint(6, 12))
        expected = {}
        for term in terms:
            distance = min(
                phone_distance(term.ipa, query[a:b], normalized=False) / len(term.ipa.split())
                for a in range(len(query))
                for b in range(a + 1, len(query) + 1)
            )
            if distance <= 0.45:
                expected[term.text] = distance
        actual = lexicon.search(query, substring=True, top_k=20)
        assert {m.text for m in actual} == expected.keys()
        for match in actual:
            assert match.distance == pytest.approx(expected[match.text])
            assert match.distance == pytest.approx(
                phone_distance(
                    match.ipa, query[match.phone_start : match.phone_end], normalized=False
                )
                / len(match.ipa.split())
            )
