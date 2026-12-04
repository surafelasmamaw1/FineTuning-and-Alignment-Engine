"""Unit tests for axolotl.utils.config_diff."""

import unittest

from axolotl.utils.config_diff import diff_configs, format_config_diff


class TestConfigDiff(unittest.TestCase):
    """Tests for nested config comparison and formatting."""

    def test_diff_configs_nested(self):
        base = {"learning_rate": 2e-4, "lora": {"r": 16, "alpha": 32}}
        updated = {"learning_rate": 1e-4, "lora": {"r": 32, "alpha": 32}, "bf16": True}
        diffs = diff_configs(base, updated)
        self.assertEqual(diffs["learning_rate"], (2e-4, 1e-4))
        self.assertEqual(diffs["lora.r"], (16, 32))
        self.assertEqual(diffs["bf16"], ("<missing>", True))
        self.assertNotIn("lora.alpha", diffs)

    def test_identical_configs_message(self):
        self.assertEqual(
            format_config_diff({"a": 1}, {"a": 1}), "No configuration differences."
        )


if __name__ == "__main__":
    unittest.main()
