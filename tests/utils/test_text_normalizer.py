"""Unit tests for axolotl.utils.text_normalizer."""

import unittest

from axolotl.utils.text_normalizer import (
    geez_char_ratio,
    has_geez_script,
    normalize_unicode_text,
)


class TestTextNormalizer(unittest.TestCase):
    """Tests for Unicode normalization and Ge'ez script auditing."""

    def test_normalize_unicode_text(self):
        self.assertEqual(normalize_unicode_text("  ሰላም   \n  አለም  "), "ሰላም አለም")

    def test_geez_detection_and_ratio(self):
        self.assertTrue(has_geez_script("ሰላም ለሁሉም"))
        self.assertFalse(has_geez_script("Hello world"))
        self.assertAlmostEqual(geez_char_ratio("ሰላም abc"), 0.5)
        self.assertEqual(geez_char_ratio("   "), 0.0)


if __name__ == "__main__":
    unittest.main()
