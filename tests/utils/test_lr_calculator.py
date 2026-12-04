"""Unit tests for axolotl.utils.lr_calculator."""

import unittest

from axolotl.utils.lr_calculator import compute_training_steps


class TestLrCalculator(unittest.TestCase):
    """Tests for training step and warmup calculation."""

    def test_compute_training_steps(self):
        stats = compute_training_steps(
            num_samples=640,
            micro_batch_size=2,
            gradient_accumulation_steps=4,
            world_size=1,
            num_epochs=3,
            warmup_ratio=0.05,
        )
        self.assertEqual(stats.effective_batch_size, 8)
        self.assertEqual(stats.steps_per_epoch, 80)
        self.assertEqual(stats.total_steps, 240)
        self.assertEqual(stats.warmup_steps, 12)

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            compute_training_steps(100, micro_batch_size=0)
        with self.assertRaises(ValueError):
            compute_training_steps(100, warmup_ratio=1.5)


if __name__ == "__main__":
    unittest.main()
