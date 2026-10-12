import random
import subprocess
import sys

import pytest

from contextvoice.phonetics import phone_distance, tokenize_ipa
from contextvoice.types import Phone, PhoneSeq


def test_feature_distance_orders_confusable_phones():
    assert phone_distance("p", "b") == pytest.approx(0.2)
    assert phone_distance("p", "b") < phone_distance("p", "s")
    assert phone_distance("i", "ɪ") < phone_distance("i", "ɑ")
    assert phone_distance("aɪ", "aʊ") < phone_distance("aɪ", "s")
    assert phone_distance("i", "iː") < phone_distance("i", "ɛ")


def test_normalization_and_compound_phones():
    assert tokenize_ipa("/ˈt͡ʃiːp/") == ("tʃ", "iː", "p")
    assert phone_distance("ˈɡeɪt", "g eɪ t") == 0
    assert (
        phone_distance(
            "k æ t", PhoneSeq([Phone("k", 0, 0.1), Phone("æ", 0.1, 0.2), Phone("t", 0.2, 0.3)])
        )
        == 0
    )
    assert phone_distance("ɑːɹ", ["ɑː", "ɹ"]) == 0
    assert tokenize_ipa("n̩") == ("n̩",)


@pytest.mark.parametrize(
    "a,b,expected", [("", "", 0), ("", "p", 1), ("p b", "", 1), ("unknown", "", 1)]
)
def test_empty_sequences(a, b, expected):
    assert phone_distance(a, b) == expected


def test_distance_symmetry_range_and_raw_edits():
    rng = random.Random(32)
    for _ in range(100):
        a = rng.choices(["p", "b", "s", "ɑ", "i", "ɪ", "?"], k=rng.randrange(10))
        b = rng.choices(["p", "b", "s", "ɑ", "i", "ɪ", "?"], k=rng.randrange(10))
        assert 0 <= phone_distance(a, b) <= 1
        assert phone_distance(a, b) == pytest.approx(phone_distance(b, a))
    assert phone_distance("p b s", "", normalized=False) == 3


def test_package_import_does_not_load_native_or_model_dependencies():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import contextvoice.phonetics; "
                "assert not any(n in sys.modules for n in "
                "['torch', 'transformers', 'phonemizer', 'espeakng_loader'])"
            ),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
