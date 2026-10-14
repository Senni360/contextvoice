import random
import string

import pytest

from contextvoice.lexicon import SoundAlikeIndex, sound_distance, spoken_forms


@pytest.mark.parametrize(
    ("heard", "term"),
    [
        ("you state", "useState"),
        ("next yes", "Next.js"),
        ("pie torch", "PyTorch"),
        ("tail wind", "Tailwind"),
        ("fast a p i", "FastAPI"),
        ("clod", "Claude"),
        ("jamma", "Gemma"),
        ("tree three", "T3"),
        ("t three", "T3"),
    ],
)
def test_mishearing_recall(heard: str, term: str):
    index = SoundAlikeIndex([term, "useReducer", "FastAPIClient"])
    hits = index.search(heard, top_k=3)
    assert hits and hits[0].term == term
    assert sound_distance(heard, term) <= 0.45


def test_format_only_near_zero():
    assert sound_distance("useState", "usestate") == 0.0
    assert sound_distance("AuthProvider", "auth provider") == 0.0
    assert sound_distance("foo_bar", "foo-bar") == 0.0


def test_unrelated_words_stay_far():
    lexicon = ["useState", "PyTorch", "Next.js", "FastAPI", "Claude"]
    for word in ("banana", "weather", "garden", "simple", "because"):
        dist = sound_distance(word, "useState")
        assert dist > 0.35
        hits = SoundAlikeIndex(lexicon).search(word, top_k=1)
        assert not hits or hits[0].distance > 0.35


def test_word_boundary_insensitive():
    assert sound_distance("you state", "useState") < sound_distance("you state", "useReducer")


def test_benchmark_20k_under_5ms():
    rng = random.Random(0)
    terms = []
    for i in range(20_000):
        prefix = rng.choice(["get", "set", "use", "on", "handle"])
        suffix = "".join(rng.choice(string.ascii_lowercase) for _ in range(4))
        terms.append(f"{prefix}{suffix.capitalize()}{i % 17}")
    index = SoundAlikeIndex(terms)
    queries = ["you state", "pie torch", "tail wind", "fast a p i", "next yes"]
    samples = []
    for q in queries:
        for _ in range(40):
            t0 = __import__("time").perf_counter()
            index.search(q, top_k=5)
            samples.append((__import__("time").perf_counter() - t0) * 1000)
    samples.sort()
    p95 = samples[int(0.95 * (len(samples) - 1))]
    assert p95 < 5.0, f"p95 query {p95:.2f}ms exceeds 5ms budget"


def test_spoken_forms_exported():
    assert "use state" in [f.casefold() for f in spoken_forms("useState")]
