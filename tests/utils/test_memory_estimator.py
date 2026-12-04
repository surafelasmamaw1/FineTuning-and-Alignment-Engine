"""Unit tests for axolotl.utils.memory_estimator."""

import unittest

from axolotl.utils.memory_estimator import estimate_model_memory_gb


class TestMemoryEstimator(unittest.TestCase):
    """Tests for VRAM memory estimation."""

    def test_bf16_qlora_vs_full_finetune(self):
        full = estimate_model_memory_gb(num_params=500_000_000, precision="bf16")
        qlora = estimate_model_memory_gb(
            num_params=500_000_000,
            precision="4bit",
            trainable_params=8_000_000,
        )
        self.assertLess(qlora.total_gb, full.total_gb)
        self.assertIn("total=", qlora.format_summary())

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            estimate_model_memory_gb(num_params=-1)
        with self.assertRaises(ValueError):
            estimate_model_memory_gb(num_params=1000, precision="fp99")


if __name__ == "__main__":
    unittest.main()
