import pytest

from contextvoice.phonetics.diagnostics import phone_error_counts, timing_sanity
from contextvoice.types import Phone, PhoneSeq


@pytest.mark.parametrize(
    ("reference", "hypothesis", "expected"),
    [
        ("p æ t", "p æ t", (0, 0, 0)),
        ("p æ t", "b æ t", (1, 0, 0)),
        ("p æ t", "p t", (0, 1, 0)),
        ("p t", "p æ t", (0, 0, 1)),
        ("p", "p æ t", (0, 0, 2)),
        ("", "", (0, 0, 0)),
    ],
)
def test_unit_per_counts(reference, hypothesis, expected):
    counts = phone_error_counts(reference, hypothesis)
    assert (counts["substitutions"], counts["deletions"], counts["insertions"]) == expected
    assert counts["edits"] == sum(expected)


def test_per_denominator_and_optional_length_normalization():
    assert phone_error_counts("p", "p æ t")["per"] == 2
    assert phone_error_counts("", "p")["per"] is None
    assert phone_error_counts("iː", "i")["per"] == 1
    assert phone_error_counts("iː", "i", ignore_length=True)["per"] == 0
    assert phone_error_counts("iː", "ɪ", ignore_length=True)["per"] == 1


def test_timing_checks_accept_sparse_ctc_runs():
    seq = PhoneSeq([Phone("p", 0.02, 0.04, 0.8), Phone("æ", 0.06, 0.12, 0.7)])
    result = timing_sanity(seq, 0.2)
    assert result["valid"]
    assert result["nonblank_coverage"] == pytest.approx(0.4)
    assert result["min_run_s"] == pytest.approx(0.02)


def test_timing_checks_detect_bounds_overlap_and_invalid_probability():
    seq = PhoneSeq([Phone("p", -0.02, 0.04, 1.1), Phone("æ", 0.03, 0.12, 0.7)])
    result = timing_sanity(seq, 0.1)
    assert not result["valid"]
    assert {e["reason"] for e in result["errors"]} == {
        "bounds",
        "probability",
        "overlap_or_reordering",
    }
    assert not timing_sanity(PhoneSeq([Phone("p", 0, 0.1, float("nan"))]), 1)["valid"]
    assert timing_sanity(PhoneSeq(), 0)["valid"]
