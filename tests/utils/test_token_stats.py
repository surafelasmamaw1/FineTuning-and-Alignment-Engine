"""Unit tests for axolotl.utils.token_stats."""

import unittest

from axolotl.utils.token_stats import analyze_tokenization_efficiency


class _MockTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split()) * 2))

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return ["<0xE1>" if i % 2 == 0 else "tok" for i in ids]


class TestTokenStats(unittest.TestCase):
    """Tests for tokenization efficiency reporting."""

    def test_analyze_tokenization_efficiency(self):
        report = analyze_tokenization_efficiency(
            ["ሰላም አለም", "", "እንዴት ነህ"], _MockTokenizer()
        )
        self.assertEqual(report.num_samples, 2)
        self.assertEqual(report.total_words, 4)
        self.assertEqual(report.total_tokens, 8)
        self.assertAlmostEqual(report.tokens_per_word, 2.0)
        self.assertAlmostEqual(report.byte_fallback_ratio, 0.5)

    def test_empty_corpus_returns_zeros(self):
        report = analyze_tokenization_efficiency([], _MockTokenizer())
        self.assertEqual(report.total_tokens, 0)
        self.assertEqual(report.chars_per_token, 0.0)


if __name__ == "__main__":
    unittest.main()
