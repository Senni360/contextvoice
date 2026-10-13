from contextvoice.acoustic_verify.policy import VerifiedSpan
from contextvoice.acoustic_verify.uncertain import crop_spelling, uncertain_crops, word_positions
from contextvoice.types import ContextBundle, Term, Transcript, WordHyp


def test_accepted_candidate_suppresses_only_its_original_uncertain_word():
    raw = Transcript(
        "night mystery", [WordHyp("night", 0.1, 0.5, 0.1), WordHyp("mystery", 0.6, 1, 0.1)]
    )
    ctx = ContextBundle([Term("NITE")])
    spans = [VerifiedSpan(0, 5, "night", "NITE", "candidate", -1)]
    crops = uncertain_crops(raw, ctx, spans, 1.5)
    assert len(crops) == 1 and crops[0].heard == "mystery"
    assert raw.text[crops[0].start_char : crops[0].end_char] == "mystery"


def test_repeated_words_match_at_distinct_positions_and_stale_record_does_not_veto():
    raw = Transcript(
        "night and night",
        [
            WordHyp("night", 0.1, 0.5, 0.1),
            WordHyp("and", 0.5, 0.7, 1),
            WordHyp("night", 0.7, 1.1, 0.1),
        ],
    )
    assert [(a, b) for a, b, _ in word_positions(raw)] == [(0, 5), (6, 9), (10, 15)]
    crops = uncertain_crops(
        raw,
        ContextBundle([Term("NITE")]),
        [VerifiedSpan(10, 15, "other", "NITE", "candidate", -1)],
        2,
    )
    assert [(s.start_char, s.end_char) for s in crops] == [(0, 5), (10, 15)]


def test_negation_and_function_words_cannot_create_low_confidence_crops():
    raw = Transcript(
        "not the maybe",
        [WordHyp("not", 0, 0.1, 0), WordHyp("the", 0.1, 0.2, 0), WordHyp("maybe", 0.2, 0.5, 1)],
    )
    assert not uncertain_crops(raw, ContextBundle(), [], 1)


def test_crop_merge_only_accepts_complete_exact_context_spellings():
    ctx = ContextBundle([Term("NITE"), Term("Cilk Plus")])
    assert crop_spelling("NITE.", ctx) == "NITE"
    assert crop_spelling(" Cilk Plus ", ctx) == "Cilk Plus"
    assert crop_spelling("nite", ctx) is None
    assert crop_spelling("The answer is NITE", ctx) is None
    assert crop_spelling("", ctx) is None
