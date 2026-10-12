import unittest

from contextvoice.eval.metrics import (
    contains_term,
    false_context_terms,
    normalize_words,
    score_text,
    term_accuracy,
    word_error_rate,
)


class MetricTests(unittest.TestCase):
    def test_exact_case_sensitive_identifier_boundaries(self):
        self.assertTrue(contains_term("useState()", "useState"))
        for hypothesis in ("UseState", "useStateful", "my_useState", "useState2", "éuseState"):
            self.assertFalse(contains_term(hypothesis, "useState"), hypothesis)

    def test_literal_punctuation_and_phrases(self):
        self.assertTrue(contains_term("edit AuthProvider.tsx, then C++", "AuthProvider.tsx"))
        self.assertFalse(contains_term("AuthProviderXtsx", "AuthProvider.tsx"))
        self.assertTrue(contains_term("use C++!", "C++"))
        self.assertFalse(contains_term("use C++17", "C++"))
        self.assertTrue(contains_term("add 'React Query'", "React Query"))
        self.assertFalse(contains_term("React  Query", "React Query"))

    def test_term_repetitions_do_not_change_denominator(self):
        self.assertEqual(term_accuracy("useState useState", ["useState", "useState"]), 1)
        self.assertIsNone(term_accuracy("anything", []))

    def test_false_alarms_distinct_and_reference_specific(self):
        self.assertEqual(
            false_context_terms(
                "useStateful", "useStateful Redux Redux", ["useState", "Redux", "Redux"]
            ),
            ["Redux"],
        )
        self.assertEqual(false_context_terms("useState", "useState", ["useState"]), [])
        self.assertEqual(false_context_terms("redux", "Redux", ["Redux"]), ["Redux"])

    def test_unicode_punctuation_and_case_normalization(self):
        self.assertEqual(normalize_words("“DON’T” use_state, ＡＢＣ!"), ["dont", "usestate", "abc"])
        self.assertEqual(word_error_rate("Hello, WORLD!", "hello world"), 0)
        self.assertEqual(word_error_rate("can't re-name", "cant rename"), 0)

    def test_wer_substitution_insertion_deletion(self):
        self.assertEqual(word_error_rate("a b c", "a x c"), 1 / 3)
        self.assertEqual(word_error_rate("a b", "a b c"), 0.5)
        self.assertEqual(word_error_rate("a b", "a"), 0.5)
        self.assertEqual(word_error_rate("a", "x y z"), 3)

    def test_empty_reference_policy(self):
        self.assertEqual(word_error_rate("", ""), 0)
        self.assertEqual(word_error_rate("...", "two words"), 2)
        self.assertEqual(word_error_rate("two words", ""), 1)

    def test_score_contains_raw_counts(self):
        metrics = score_text(
            "call useState", "call UseState Redux", ["useState"], ["useState", "Redux"]
        )
        self.assertEqual((metrics.target_hits, metrics.target_count, metrics.term_acc), (0, 1, 0))
        self.assertEqual((metrics.term_fa, metrics.word_errors, metrics.reference_words), (1, 1, 2))

    def test_invalid_term_and_reference_targets(self):
        for term in ("", " useState"):
            with self.assertRaises(ValueError):
                contains_term("useState", term)
        with self.assertRaises(ValueError):
            score_text("useStateful", "useState", ["useState"])
