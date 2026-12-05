"""Unit tests for axolotl.utils.eval_metrics."""

import unittest

from axolotl.utils.eval_metrics import (
    compute_exact_match,
    compute_token_f1,
    evaluate_prediction_batch,
)


class TestEvalMetrics(unittest.TestCase):
    """Tests for Exact Match and Token F1 evaluation helpers."""

    def test_exact_match_and_token_f1(self):
        self.assertEqual(compute_exact_match("ሰላም  አለም", "ሰላም አለም"), 1.0)
        self.assertEqual(compute_exact_match("hello", "world"), 0.0)
        self.assertAlmostEqual(compute_token_f1("a b c", "a b d"), 2 / 3)
        self.assertEqual(compute_token_f1("", ""), 1.0)
        self.assertEqual(compute_token_f1("abc", ""), 0.0)

    def test_evaluate_prediction_batch(self):
        summary = evaluate_prediction_batch(["a b", "x"], ["a b", "y"])
        self.assertEqual(summary.num_examples, 2)
        self.assertAlmostEqual(summary.exact_match, 0.5)
        self.assertAlmostEqual(summary.token_f1, 0.5)

    def test_mismatched_lengths_raise(self):
        with self.assertRaises(ValueError):
            evaluate_prediction_batch(["a"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
